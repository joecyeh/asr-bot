"""
語者標籤（Speaker Diarization）模組。

使用 pyannote-audio 辨識音訊中的不同語者，為每個語音段落標註語者身份。
"""

from dataclasses import dataclass

from .logger import get_logger


@dataclass
class SpeakerSegment:
    """語者標籤段落。"""

    speaker: str
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


# 模組層級快取，避免重複載入
_pipeline = None


def _patch_hf_hub_compat() -> None:
    """
    讓 pyannote 3.x 的 use_auth_token 參數與新版 huggingface_hub 相容。

    新版 hub 移除了 use_auth_token（改名 token），pyannote 3.x 內部仍在使用；
    此處包一層轉譯。冪等：重複呼叫不會重複包裝。
    """
    import huggingface_hub

    for name in ("hf_hub_download", "snapshot_download"):
        original = getattr(huggingface_hub, name, None)
        if original is None or getattr(original, "_asr_bot_compat", False):
            continue

        def make_compat(fn):
            def compat(*args, use_auth_token=None, **kwargs):
                if use_auth_token is not None and "token" not in kwargs:
                    kwargs["token"] = use_auth_token
                return fn(*args, **kwargs)

            compat._asr_bot_compat = True
            return compat

        setattr(huggingface_hub, name, make_compat(original))


def _load_pipeline(device: str, hf_token: str):
    """
    載入 pyannote speaker diarization pipeline（單例快取）。

    Args:
        device: 運算裝置 ("cuda:0" or "cpu")。
        hf_token: HuggingFace API Token。

    Returns:
        已載入的 diarization pipeline。
    """
    import os

    import torch

    # 必須在 import pyannote 之前打補丁：pyannote 3.x 內部呼叫
    # hf_hub_download(use_auth_token=...)，新版 huggingface_hub 已移除該參數。
    # （升級 pyannote 4.x 會連動更換 torch 版本，對本環境風險過大）
    _patch_hf_hub_compat()
    from pyannote.audio import Pipeline

    global _pipeline
    if _pipeline is not None:
        return _pipeline

    logger = get_logger(__name__)
    logger.info("正在載入語者標籤模型 (pyannote/speaker-diarization-3.1)...")

    # token 一律走環境變數傳遞：pyannote 3.x 的 use_auth_token kwarg 會轉傳給
    # 新版 huggingface_hub（已移除該參數）而 TypeError；環境變數則新舊版皆支援
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    # torch 2.6 起 torch.load 預設 weights_only=True，會拒載 pyannote 3.1 的
    # checkpoint（含 TorchVersion 等 global）。官方權重屬信任來源，
    # 僅在載入 pipeline 期間放行，載完即還原。
    _orig_torch_load = torch.load

    def _load_trusted(*args, **kwargs):
        # 呼叫端（lightning）可能明確傳 True，需強制覆寫
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _load_trusted
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    finally:
        torch.load = _orig_torch_load
    if pipeline is None:
        raise ValueError(
            "pyannote pipeline 載入失敗：HF_TOKEN 無效，"
            "或尚未在 HuggingFace 接受 pyannote/speaker-diarization-3.1 模型條款。"
        )

    pipeline.to(torch.device(device))

    # 全部成功後才寫入模組快取，避免半初始化狀態被後續呼叫重用
    _pipeline = pipeline
    logger.info("語者標籤模型載入完成 ✓")
    return _pipeline


def run_diarization(
    wav_path: str,
    device: str = "cpu",
    hf_token: str = "",
) -> list[SpeakerSegment]:
    """
    對音訊檔案執行語者標籤辨識。

    Args:
        wav_path: WAV 音訊檔案路徑。
        device: 運算裝置。
        hf_token: HuggingFace API Token。

    Returns:
        list[SpeakerSegment]: 語者段落列表，依時間排序。

    Raises:
        ValueError: 當 hf_token 為空時。
    """
    logger = get_logger(__name__)

    if not hf_token:
        raise ValueError(
            "語者標籤需要 HuggingFace API Token。"
            "請在 .env 中設定 HF_TOKEN，"
            "並在 HuggingFace 上接受 pyannote/speaker-diarization-3.1 模型條款。"
        )

    pipeline = _load_pipeline(device, hf_token)

    logger.info(f"正在執行語者標籤辨識：{wav_path}")
    output = pipeline(wav_path)

    # 新版 pyannote 回傳 DiarizeOutput dataclass，取 speaker_diarization 屬性
    annotation = getattr(output, "speaker_diarization", output)

    # 將 pyannote 輸出轉換為 SpeakerSegment
    # 語者標籤正規化：SPEAKER_00 → Speaker 1（依出現順序編號）
    speaker_map: dict[str, str] = {}
    segments: list[SpeakerSegment] = []

    for turn, _, speaker_label in annotation.itertracks(yield_label=True):
        if speaker_label not in speaker_map:
            speaker_map[speaker_label] = f"Speaker {len(speaker_map) + 1}"

        segments.append(
            SpeakerSegment(
                speaker=speaker_map[speaker_label],
                start_sec=turn.start,
                end_sec=turn.end,
            )
        )

    logger.info(
        f"語者標籤辨識完成：偵測到 {len(speaker_map)} 位語者，"
        f"共 {len(segments)} 個段落"
    )

    return segments

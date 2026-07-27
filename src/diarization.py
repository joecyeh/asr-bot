"""
語者標籤（Speaker Diarization）模組。

使用 pyannote/speaker-diarization-community-1 辨識音訊中的不同語者。
模型在獨立的 pyannote 4.x 環境（sidecar/diar_runner.py）以子行程執行：
主環境的 pyannote 3.x 與新版 torch / huggingface_hub 已不相容，
而 community-1 在吵雜真實音訊與語者計數上明顯優於 3.1。
"""

import json
import math
import os
import subprocess
from dataclasses import dataclass

from .logger import get_logger

_RUNNER_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sidecar",
    "diar_runner.py",
)

# 逾時下限（秒）;實際依音檔長度放寬(見 run_diarization)
_MIN_TIMEOUT_SEC = 1800


@dataclass
class SpeakerSegment:
    """語者標籤段落。"""

    speaker: str
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def run_diarization(
    wav_path: str,
    device: str = "cpu",
    hf_token: str = "",
    diar_python: str = "",
    merge_gap_sec: float = 0.6,
    max_duration_sec: float = 20.0,
) -> list[SpeakerSegment]:
    """
    對音訊檔案執行語者分離（community-1，獨立環境子行程）。

    Args:
        wav_path: WAV 音訊檔案路徑。
        device: 保留參數（子行程自行偵測 CUDA）。
        hf_token: HuggingFace API Token。
        diar_python: pyannote 4.x 環境的 Python 直譯器路徑。
        merge_gap_sec: 同語者相鄰段落合併的最大間隔。
        max_duration_sec: 單段長度上限；超長段（含 pyannote 原生長段）
            均分拆開後才回傳。

    Returns:
        list[SpeakerSegment]: 語者段落列表，依時間排序。

    Raises:
        ValueError: token 或直譯器路徑缺失。
        RuntimeError: 子行程執行失敗。
    """
    logger = get_logger(__name__)

    if not hf_token:
        raise ValueError(
            "語者標籤需要 HuggingFace API Token。"
            "請在 .env 中設定 HF_TOKEN，"
            "並在 HuggingFace 上接受 pyannote/speaker-diarization-community-1 模型條款。"
        )
    if not diar_python or not os.path.exists(diar_python):
        raise ValueError(
            f"DIAR_PYTHON（pyannote 4.x 環境）不存在：{diar_python!r}"
        )

    logger.info(f"正在執行語者分離（community-1）：{wav_path}")

    env = dict(os.environ)
    env["HF_TOKEN"] = hf_token

    # 逾時依音檔長度放寬(CPU fallback 時長檔可能遠超 30 分鐘)
    try:
        import torchaudio

        info = torchaudio.info(wav_path)
        duration_sec = info.num_frames / info.sample_rate
    except Exception:
        duration_sec = 0.0
    timeout_sec = max(_MIN_TIMEOUT_SEC, int(duration_sec * 3))

    proc = subprocess.run(
        [diar_python, _RUNNER_SCRIPT, "--wav", os.path.abspath(wav_path)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"語者分離子行程失敗（exit {proc.returncode}）："
            f"{proc.stderr.strip()[-300:]}"
        )

    # stdout 最後一個非空行為結果 JSON（前面可能有函式庫雜訊輸出）
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("語者分離子行程沒有輸出結果")
    turns = json.loads(lines[-1])["turns"]

    segments = [
        SpeakerSegment(
            speaker=t["speaker"],
            start_sec=float(t["start"]),
            end_sec=float(t["end"]),
        )
        for t in turns
    ]
    segments = _merge_adjacent_same_speaker(
        segments, merge_gap_sec=merge_gap_sec, max_duration_sec=max_duration_sec
    )
    segments = _split_overlong(segments, max_duration_sec)
    speakers = {s.speaker for s in segments}

    logger.info(
        f"語者分離完成：偵測到 {len(speakers)} 位語者，共 {len(segments)} 個段落"
    )
    return segments


def _merge_adjacent_same_speaker(
    segments: list[SpeakerSegment],
    merge_gap_sec: float = 0.6,
    max_duration_sec: float = 20.0,
) -> list[SpeakerSegment]:
    """
    合併相鄰的同語者段落。

    exclusive diarization 會在語者換手處切出大量極短微段，
    合併後每段有足夠上下文供 ASR 辨識，也大幅減少推論次數。
    """
    if not segments:
        return []

    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start_sec - prev.end_sec
        if (
            seg.speaker == prev.speaker
            and gap <= merge_gap_sec
            and (seg.end_sec - prev.start_sec) <= max_duration_sec
        ):
            merged[-1] = SpeakerSegment(
                speaker=prev.speaker,
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
            )
        else:
            merged.append(seg)
    return merged


def _split_overlong(
    segments: list[SpeakerSegment],
    max_duration_sec: float,
) -> list[SpeakerSegment]:
    """
    把超過上限的段落均分拆開（繼承語者，時間軸連續）。

    合併只擋「越合越長」，擋不住 pyannote 對單人長講原生回傳的超長段；
    FireRed 位置編碼上限 5000 frames（約 200 秒），超長段會在編碼器內
    炸掉且被上游 runtime 吞成空結果（實測 210s 即觸發）。均分而非固定
    長度切，避免留下畸形微段尾巴。
    """
    if max_duration_sec <= 0:
        # 與 vad.py 的 _split_long_segments 語意一致:<=0 = 無上限。
        # 注意:不拆段會失去 FireRed 200 秒位置編碼上限的保護
        return segments

    out: list[SpeakerSegment] = []
    for seg in segments:
        n = math.ceil(seg.duration_sec / max_duration_sec)
        if n <= 1:
            out.append(seg)
            continue
        step = seg.duration_sec / n
        for i in range(n):
            out.append(
                SpeakerSegment(
                    speaker=seg.speaker,
                    start_sec=seg.start_sec + i * step,
                    # 末段用原始終點，避免浮點累積誤差
                    end_sec=seg.end_sec if i == n - 1 else seg.start_sec + (i + 1) * step,
                )
            )
    return out

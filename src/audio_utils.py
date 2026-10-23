"""
音訊工具模組。

負責音訊格式轉換（m4a/ogg/mp3 → wav，另有 Demucs 用的 44.1kHz 立體聲中繼檔）、
呼叫人聲分離子行程，以及暫存檔與殘檔清理。
"""

import os
import subprocess
import tempfile
from pathlib import Path

from .logger import get_logger

logger = get_logger(__name__)

# 支援的音訊格式（ffmpeg 可處理）
SUPPORTED_EXTENSIONS = {".m4a", ".mp3", ".ogg", ".oga", ".flac", ".wav", ".wma", ".aac", ".opus"}


def is_supported_audio(file_path: str) -> bool:
    """
    檢查檔案是否為支援的音訊格式。

    Args:
        file_path: 檔案路徑。

    Returns:
        bool: 是否為支援的音訊格式。
    """
    ext = Path(file_path).suffix.lower()
    return ext in SUPPORTED_EXTENSIONS


def convert_to_wav(input_path: str, output_dir: str | None = None) -> str:
    """
    將音訊檔案轉換為 WAV 格式。

    如果輸入已是 WAV 格式，直接回傳原路徑。
    否則以 ffmpeg 串流轉換並存到暫存目錄。

    Args:
        input_path: 輸入音訊檔案路徑。
        output_dir: 輸出目錄。若為 None，使用系統暫存目錄。

    Returns:
        str: WAV 檔案路徑。
    """
    ext = Path(input_path).suffix.lower()

    # 若已是 wav，直接回傳
    if ext == ".wav":
        logger.info(f"音訊已是 WAV 格式，無需轉換：{input_path}")
        return input_path

    logger.info(f"正在將音訊轉換為 WAV 格式：{input_path} ({ext})")

    # 決定輸出路徑
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="asr_")

    stem = Path(input_path).stem
    output_path = os.path.join(output_dir, f"{stem}.wav")

    # ffmpeg 串流轉檔（失敗時不殘留部分寫入的檔案與空暫存目錄）。
    # 不經 pydub:整檔 PCM 進 RAM 的峰值與檔長成正比,
    # 4 小時 44.1kHz 立體聲實測 4.8GB → WSL2 被 OOM 擊殺
    try:
        _ffmpeg_convert(input_path, output_path, channels=1, rate=16000)
    except BaseException:  # 含 KeyboardInterrupt:Ctrl-C 也不留部分寫入的大檔
        if os.path.exists(output_path):
            os.remove(output_path)
        if os.path.basename(output_dir).startswith("asr_") and not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise

    logger.info(f"音訊轉換完成：{output_path}")
    return output_path


def convert_to_wav_hq(input_path: str) -> str:
    """
    轉換為 44.1kHz stereo 高品質 WAV（Demucs 輸入用）。

    人聲分離不可吃 16kHz mono——先降頻會丟失頻寬與立體聲線索且不可復原，
    故另走高品質中繼檔。回傳暫存檔路徑，呼叫端負責清理。
    """
    logger.info(f"正在產生高品質中繼 WAV（44.1kHz stereo）：{input_path}")
    output_dir = tempfile.mkdtemp(prefix="asr_hq_")
    output_path = os.path.join(output_dir, Path(input_path).stem + "_hq.wav")
    try:
        _ffmpeg_convert(input_path, output_path, channels=2, rate=44100)
    except BaseException:  # 含 KeyboardInterrupt:Ctrl-C 也不留部分寫入的大檔
        if os.path.exists(output_path):
            os.remove(output_path)
        if not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise
    return output_path


# 轉檔逾時:轉 PCM 遠快於即時(4 小時實測 35 秒),1 小時是超保守上限。
# 掛住的 ffmpeg(畸形/截斷串流)不得永久佔住轉錄鎖;逾時由 subprocess 收屍
_FFMPEG_TIMEOUT_SEC = 3600


def _ffmpeg_convert(input_path: str, output_path: str, channels: int, rate: int) -> None:
    """以 ffmpeg 子行程串流轉出 PCM WAV,RAM 用量為常數級、與檔長無關。"""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", input_path,
            "-ac", str(channels), "-ar", str(rate),
            "-c:a", "pcm_s16le",
            output_path,
        ],
        capture_output=True,
        text=True,
        timeout=_FFMPEG_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 轉檔失敗（exit {proc.returncode}）："
            f"{proc.stderr.strip()[-300:]}"
        )


def _validate_wav_output(path: str, expect_duration_sec: float) -> None:
    """驗證 runner 產出的 WAV：存在、可解碼、16kHz、長度合理。"""
    import torchaudio

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"人聲分離輸出不存在或為空：{path}")
    info = torchaudio.info(path)
    if info.sample_rate != 16_000:
        raise RuntimeError(f"人聲分離輸出取樣率異常：{info.sample_rate}")
    duration = info.num_frames / info.sample_rate
    if abs(duration - expect_duration_sec) > max(2.0, expect_duration_sec * 0.02):
        raise RuntimeError(
            f"人聲分離輸出長度異常：{duration:.1f}s（預期 {expect_duration_sec:.1f}s）"
        )


def separate_vocals(
    hq_wav_path: str,
    tool_python: str,
    model: str = "04573f0d",
    mix_ratio: float = 0.8,
) -> tuple[str, str]:
    """
    以 Demucs（獨立環境子行程）做人聲分離。

    Args:
        hq_wav_path: 44.1kHz stereo 高品質 WAV（convert_to_wav_hq 產出）。
        tool_python: venv_diar 的 Python 直譯器（含 demucs 與 torch cu126）。
        model: Demucs 模型（預設 htdemucs_ft 的 vocals specialist）。
        mix_ratio: vocals 混合比例（asr_input = ratio*vocals + (1-ratio)*original）。

    Returns:
        (mix_path, original_path): 皆 16kHz mono，長度精確對齊，呼叫端負責清理。
        mix goes to VAD and ASR; the original goes to the separation quality
        check's VAD when the input was not converted.
    """
    import json
    import subprocess

    import torchaudio

    runner = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sidecar",
        "vocal_separate.py",
    )
    # 兩個輸出路徑先設 None，建立動作放進 try——第二個 mkstemp 或
    # torchaudio.info 失敗時，已建立的空檔才不會漏在 /tmp
    mix_path = None
    orig_path = None
    try:
        fd, mix_path = tempfile.mkstemp(suffix=".wav", prefix="vocmix_")
        os.close(fd)
        fd, orig_path = tempfile.mkstemp(suffix=".wav", prefix="vocorig_")
        os.close(fd)

        info = torchaudio.info(hq_wav_path)
        duration_sec = info.num_frames / info.sample_rate
        # timeout 依音訊長度計算（GPU RTF 遠低於 2x，此為含 CPU fallback 的保守值）
        timeout_sec = max(3600, int(duration_sec * 2))

        proc = subprocess.run(
            [
                tool_python, runner,
                "--wav", os.path.abspath(hq_wav_path),
                "--out-mix", mix_path,
                "--out-original", orig_path,
                "--model", model,
                "--mix-ratio", str(mix_ratio),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"人聲分離子行程失敗（exit {proc.returncode}）："
                f"{proc.stderr.strip()[-300:]}"
            )
        # 只信任我們指定的輸出路徑，不採用 runner 回傳的任意路徑
        _validate_wav_output(mix_path, duration_sec)
        _validate_wav_output(orig_path, duration_sec)
        logger.info(f"人聲分離完成：mix={mix_path}")
        return mix_path, orig_path
    except Exception:
        cleanup_temp_files(*(p for p in (mix_path, orig_path) if p))
        raise


def cleanup_temp_files(*paths: str) -> None:
    """
    清除暫存檔案，若父目錄為空的 asr_ 暫存目錄也一併刪除。

    Args:
        *paths: 要刪除的檔案路徑。
    """
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
                logger.debug(f"已刪除暫存檔案：{path}")
                parent = os.path.dirname(path)
                if os.path.basename(parent).startswith("asr_") and not os.listdir(parent):
                    os.rmdir(parent)
                    logger.debug(f"已刪除暫存目錄：{parent}")
        except OSError as e:
            logger.warning(f"刪除暫存檔案失敗：{path}，錯誤：{e}")


# 本專案所有暫存產物的前綴（新增產物時同步維護，殘檔清理靠這份清單）
_STALE_FILE_PATTERNS = ("tg_audio_*", "transcript_*", "vocmix_*", "vocorig_*", "vad_seg_*")
_STALE_DIR_PATTERN = "asr_*"  # 同時涵蓋 asr_ 與 asr_hq_ 暫存目錄


def cleanup_stale_temp_files(max_age_hours: float = 24.0) -> None:
    """
    清理殘留的暫存產物（crash / SIGKILL 留下的孤兒檔）。

    Args:
        max_age_hours: 只清超過此時數的檔案。傳 0 表示無條件全清——
            bot 啟動時用 0：Telegram 輪詢天然互斥（同 token 兩個實例會衝突），
            啟動當下帶這些前綴的檔案必為上一輪殘留，不清就要等下次重啟。
    """
    import glob
    import shutil
    import time

    cutoff = time.time() - max_age_hours * 3600
    tmp_dir = tempfile.gettempdir()
    removed = 0
    failed = 0
    for pattern in _STALE_FILE_PATTERNS:
        for path in glob.glob(os.path.join(tmp_dir, pattern)):
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
                    removed += 1
            except OSError as e:
                failed += 1
                logger.warning(f"清理殘留暫存檔失敗：{path}（{e}）")
    for path in glob.glob(os.path.join(tmp_dir, _STALE_DIR_PATTERN)):
        try:
            if os.path.isdir(path) and os.path.getmtime(path) < cutoff:
                shutil.rmtree(path)
                removed += 1
        except OSError as e:
            failed += 1
            logger.warning(f"清理殘留暫存目錄失敗：{path}（{e}）")
    if removed:
        logger.info(f"已清理 {removed} 個殘留暫存檔")
    if failed:
        logger.warning(f"有 {failed} 個殘留暫存檔清不掉，將於下輪清理重試")

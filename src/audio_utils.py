"""
音訊工具模組。

負責音訊格式轉換（m4a/ogg/mp3 → wav），讓模型可用 librosa 讀取。
"""

import os
import tempfile
from pathlib import Path

from pydub import AudioSegment

from .logger import get_logger

logger = get_logger(__name__)

# 支援的音訊格式（pydub 可處理）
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
    否則使用 pydub（ffmpeg）轉換並存到暫存目錄。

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

    # 讀取音訊
    audio = AudioSegment.from_file(input_path)

    # 轉換為 mono, 16kHz
    audio = audio.set_channels(1).set_frame_rate(16000)

    # 決定輸出路徑
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="asr_")

    stem = Path(input_path).stem
    output_path = os.path.join(output_dir, f"{stem}.wav")

    # 匯出（失敗時不殘留部分寫入的檔案與空暫存目錄）
    try:
        audio.export(output_path, format="wav")
    except Exception:
        if os.path.exists(output_path):
            os.remove(output_path)
        if os.path.basename(output_dir).startswith("asr_") and not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise

    logger.info(f"音訊轉換完成：{output_path}")
    return output_path


def separate_vocals(wav_path: str, tool_python: str, timeout_sec: int = 3600) -> str:
    """
    以 Demucs（獨立環境子行程）從錄音中抽出人聲 stem。

    Args:
        wav_path: 輸入 WAV 路徑。
        tool_python: venv_diar 的 Python 直譯器（含 demucs 與 torch cu126）。
        timeout_sec: 子行程逾時秒數。

    Returns:
        str: 人聲 WAV 暫存檔路徑（16k mono），呼叫端負責清理。
    """
    import json
    import subprocess

    runner = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sidecar",
        "vocal_separate.py",
    )
    temp_fd, out_path = tempfile.mkstemp(suffix=".wav", prefix="vocals_")
    os.close(temp_fd)

    try:
        proc = subprocess.run(
            [tool_python, runner, "--wav", os.path.abspath(wav_path), "--out", out_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"人聲分離子行程失敗（exit {proc.returncode}）："
                f"{proc.stderr.strip()[-300:]}"
            )
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        result_path = json.loads(lines[-1])["vocals"]
        logger.info(f"人聲分離完成：{result_path}")
        return result_path
    except Exception:
        cleanup_temp_files(out_path)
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

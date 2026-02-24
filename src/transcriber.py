"""
轉錄器模組。

整合 ASR 模型、VAD 與音訊工具，提供完整的轉錄流程。
"""

from dataclasses import dataclass
from typing import Optional

from .asr_base import ASRModelBase, ASRResult, ASRSegment
from .audio_utils import convert_to_wav, cleanup_temp_files
from .config import AppConfig
from .logger import get_logger


@dataclass
class TranscriptResult:
    """轉錄結果。"""

    # 原始文字（無時間戳）
    text: str = ""
    # 偵測到的語言
    language: str = ""
    # 格式化文字（含時間戳）
    formatted_text: str = ""
    # 原始時間戳記資料
    time_stamps: Optional[list] = None


def _format_time(seconds: float) -> str:
    """
    將秒數格式化為 [MM:SS] 或 [HH:MM:SS]。

    Args:
        seconds: 秒數。

    Returns:
        str: 格式化的時間字串。
    """
    total_sec = int(seconds)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60

    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def _format_transcript_with_timestamps(text: str, time_stamps: list) -> str:
    """
    將轉錄文字與時間戳記合併為格式化文字。

    直接使用模型產生的段落分割，每個段落標註起止時間。

    Args:
        text: 原始轉錄文字。
        time_stamps: 時間戳記列表（ASRSegment）。

    Returns:
        str: 帶時間戳的格式化文字。
    """
    if not time_stamps:
        return text

    result_parts = []
    for ts in time_stamps:
        start = _format_time(ts.start_time)
        end = _format_time(ts.end_time)
        result_parts.append(f"{start} - {end}  {ts.text}")

    return "\n".join(result_parts)


def _transcribe_single(
    model: ASRModelBase,
    wav_path: str,
    config: AppConfig,
    offset_sec: float = 0.0,
) -> Optional[ASRResult]:
    """
    轉錄單一音訊段落，並對時間戳加上偏移量。

    Args:
        model: ASR 模型。
        wav_path: WAV 檔案路徑。
        config: 設定。
        offset_sec: 時間偏移量（秒），用於 VAD 段落對齊回原始音檔時間。

    Returns:
        ASRResult 或 None。
    """
    results = model.transcribe(
        audio=wav_path,
        language=None,
        return_time_stamps=config.enable_timestamps,
    )

    if not results:
        return None

    result = results[0]

    # 若有偏移量，調整時間戳
    if offset_sec > 0 and result.time_stamps:
        result.time_stamps = [
            ASRSegment(
                text=ts.text,
                start_time=ts.start_time + offset_sec,
                end_time=ts.end_time + offset_sec,
            )
            for ts in result.time_stamps
        ]

    return result


def transcribe_file(
    model: ASRModelBase,
    file_path: str,
    config: AppConfig,
) -> TranscriptResult:
    """
    轉錄音訊檔案。

    若啟用 VAD：先偵測語音段落，逐段送 ASR，合併結果。
    若未啟用 VAD：直接整段送 ASR。

    Args:
        model: 已載入的 ASR 模型（ASRModelBase 介面）。
        file_path: 音訊檔案路徑。
        config: 應用程式設定。

    Returns:
        TranscriptResult: 轉錄結果。
    """
    logger = get_logger(__name__, config.log_level)

    # 1. 轉換音訊格式
    logger.info(f"開始處理音訊檔案：{file_path}")
    wav_path = convert_to_wav(file_path)
    is_temp = wav_path != file_path

    try:
        if config.enable_vad:
            return _transcribe_with_vad(model, wav_path, config)
        else:
            return _transcribe_direct(model, wav_path, config)

    finally:
        if is_temp:
            cleanup_temp_files(wav_path)


def _transcribe_direct(
    model: ASRModelBase,
    wav_path: str,
    config: AppConfig,
) -> TranscriptResult:
    """直接轉錄（不使用 VAD）。"""
    logger = get_logger(__name__, config.log_level)

    logger.info("正在執行語音辨識（無 VAD）...")
    result = _transcribe_single(model, wav_path, config)

    if not result or not result.text.strip():
        logger.warning("模型未回傳任何結果")
        return TranscriptResult()

    logger.info(f"語音辨識完成，偵測語言：{result.language}")
    return _build_transcript_result(result, config, logger)


def _transcribe_with_vad(
    model: ASRModelBase,
    wav_path: str,
    config: AppConfig,
) -> TranscriptResult:
    """使用 VAD 前處理後逐段轉錄。"""
    from .vad import detect_speech_segments, extract_segment

    logger = get_logger(__name__, config.log_level)

    # 1. VAD 偵測語音段落
    segments = detect_speech_segments(wav_path)

    if not segments:
        logger.warning("VAD 未偵測到語音，跳過轉錄")
        return TranscriptResult()

    # 2. 逐段轉錄
    all_text_parts = []
    all_time_stamps = []
    detected_language = ""
    temp_files = []

    for i, seg in enumerate(segments):
        logger.info(
            f"正在轉錄語音段落 {i + 1}/{len(segments)} "
            f"({seg.start_sec:.1f}s - {seg.end_sec:.1f}s, "
            f"長度 {seg.duration_sec:.1f}s)"
        )

        # VAD 建議的 padding
        pad_sec = 0.4
        actual_start_sec = max(0.0, seg.start_sec - pad_sec)

        # 擷取段落音訊（帶前後緩衝）
        seg_wav = extract_segment(wav_path, seg.start_sec, seg.end_sec, pad_sec=pad_sec)
        temp_files.append(seg_wav)

        # 轉錄，帶偏移量（必須使用帶有 padding 的實際開始時間，否則時間戳會偏差）
        result = _transcribe_single(model, seg_wav, config, offset_sec=actual_start_sec)

        if result and result.text.strip():
            all_text_parts.append(result.text)
            if result.time_stamps:
                all_time_stamps.extend(result.time_stamps)
            if not detected_language:
                detected_language = result.language

    # 清除暫存段落檔案
    if temp_files:
        cleanup_temp_files(*temp_files)

    if not all_text_parts:
        logger.warning("所有段落均無辨識結果")
        return TranscriptResult()

    # 3. 合併結果
    merged_text = "".join(all_text_parts)
    merged_result = ASRResult(
        text=merged_text,
        language=detected_language,
        time_stamps=all_time_stamps if all_time_stamps else None,
    )

    logger.info(
        f"語音辨識完成，共 {len(segments)} 個段落，"
        f"偵測語言：{detected_language}"
    )

    return _build_transcript_result(merged_result, config, logger)


def _build_transcript_result(
    result: ASRResult,
    config: AppConfig,
    logger,
) -> TranscriptResult:
    """從 ASRResult 建立 TranscriptResult（含格式化時間戳）。"""
    formatted_text = result.text

    if config.enable_timestamps and result.time_stamps:
        formatted_text = _format_transcript_with_timestamps(
            result.text, result.time_stamps
        )
        logger.info(f"已產生帶時間戳記的逐字稿，共 {len(result.time_stamps)} 個標記")
    else:
        logger.info("未產生時間戳記，使用純文字逐字稿")

    return TranscriptResult(
        text=result.text,
        language=result.language,
        formatted_text=formatted_text,
        time_stamps=result.time_stamps,
    )

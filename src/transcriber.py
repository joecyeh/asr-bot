"""
轉錄器模組。

整合 ASR 模型、VAD 與音訊工具，提供完整的轉錄流程。
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Optional

from .asr_base import ASRModelBase, ASRSegment
from .audio_utils import convert_to_wav, cleanup_temp_files
from .config import AppConfig
from .logger import get_logger


class TranscriptionCancelled(Exception):
    """使用者要求停止轉錄（/stop）。呼叫端據此回報「已取消」而非錯誤。"""


def _check_cancelled(cancel_event) -> None:
    """合作式取消檢查點：cancel_event 已設則中止轉錄。"""
    if cancel_event is not None and cancel_event.is_set():
        raise TranscriptionCancelled()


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


def _report_progress(on_progress, text: str, logger) -> None:
    """回報目前階段；回呼失敗只記警告，不影響轉錄。沒給回呼時不動作。"""
    if on_progress is None:
        return
    try:
        on_progress(text)
    except Exception as e:
        logger.warning(f"進度回呼失敗（不影響轉錄）：{e}")


def _format_time(seconds: float) -> str:
    """
    將秒數格式化為 MM:SS 或 HH:MM:SS。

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
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_transcript_with_timestamps(
    text: str,
    time_stamps: list,
    include_speakers: bool = False,
    include_timestamps: bool = True,
) -> str:
    """
    將轉錄文字與時間戳記合併為格式化文字。

    Args:
        text: 原始轉錄文字。
        time_stamps: 時間戳記列表（ASRSegment）。
        include_speakers: 是否在輸出中包含語者標籤。
        include_timestamps: 是否在輸出中包含時間區間
            （語者路徑在 ENABLE_TIMESTAMPS=false 時仍需語者標籤與標記行）。

    Returns:
        str: 格式化文字。
    """
    if not time_stamps:
        return text

    result_parts = []
    for ts in time_stamps:
        prefix_parts = []
        if include_speakers and ts.speaker:
            prefix_parts.append(f"[{ts.speaker}]")
        if include_timestamps:
            start = _format_time(ts.start_time)
            end = _format_time(ts.end_time)
            prefix_parts.append(f"[{start} - {end}]")
        if prefix_parts:
            result_parts.append(f"{' '.join(prefix_parts)}  {ts.text}")
        else:
            result_parts.append(ts.text)

    return "\n".join(result_parts)


import re

# 幻覺迴圈偵測：Whisper 系模型在小聲/噪音段會輸出「冰冰冰冰…」「笑笑笑…」
# 這類無限重複。閾值取保守值，避免誤殺真實口語（如「對對對」「哈哈哈」）。
_HALLUCINATION_PATTERNS = [
    re.compile(r"(.)\1{9,}"),        # 單字連續 10 次以上
    re.compile(r"(..)\1{5,}"),       # 雙字詞組連續 6 次以上
    re.compile(r"(...)\1{4,}"),      # 三字詞組連續 5 次以上
    re.compile(r"(.{4,6})\1{3,}"),   # 4-6 字詞組連續 4 次以上（如「謝謝觀看」迴圈）
]


def _is_hallucination_loop(text: str) -> bool:
    """判斷段落文字是否為幻覺重複迴圈。"""
    return any(p.search(text) for p in _HALLUCINATION_PATTERNS)


def _join_texts(parts: list) -> str:
    """串接段落文字；交界兩側若都是英數字，補一個空格避免黏成一個字（如 okay+So）。"""
    merged = ""
    for part in parts:
        if (
            merged
            and part
            and merged[-1].isascii() and merged[-1].isalnum()
            and part[0].isascii() and part[0].isalnum()
        ):
            merged += " "
        merged += part
    return merged


def _detect_speech(wav_path: str, config: AppConfig) -> list:
    """以正式 VAD 參數偵測語音段落（品質檢查與下游轉錄共用同一份結果）。"""
    from .vad import detect_speech_segments

    return detect_speech_segments(
        wav_path,
        threshold=config.vad_threshold,
        min_speech_duration_ms=config.vad_min_speech_duration_ms,
        min_silence_duration_ms=config.vad_min_silence_duration_ms,
        merge_gap_sec=config.vad_merge_gap_sec,
        max_segment_duration_sec=config.vad_max_segment_duration_sec,
    )


def _separation_catastrophic(mix_cov: float, orig_cov: float, logger) -> bool:
    """
    人聲分離的災難保險：分離後 VAD 語音總長驟減時全檔回退。

    門檻（覆蓋 <50% 且絕對少 30 秒以上）只攔災難級失敗——
    正常的分離本來就會使 VAD 略縮（背景人聲被移除），不可設太敏感。
    """
    if orig_cov <= 0:
        return False
    # 絕對門檻與「原音一半」取小:短檔整段被錯殺(如 20s 全滅)也要觸發,
    # 長檔維持原本 30 秒門檻不變
    catastrophic = mix_cov < 0.5 * orig_cov and (
        (orig_cov - mix_cov) > min(30.0, 0.5 * orig_cov)
    )
    logger.info(
        f"分離品質檢查：VAD 覆蓋 原音 {orig_cov:.0f}s → 混音 {mix_cov:.0f}s"
        f"（{'災難，回退' if catastrophic else '通過'}）"
    )
    return catastrophic


def transcribe_file(
    model: ASRModelBase,
    file_path: str,
    config: AppConfig,
    cancel_event=None,
    on_progress=None,
) -> TranscriptResult:
    """
    轉錄音訊檔案。

    The remote engine gets the original file as is. Otherwise (inside the GPU
    container) the file is converted, vocal-separated when enabled, and handed
    whole to the engine's transcribe_long, which segments it and labels speakers
    itself, together with the speech segments already found.

    Args:
        model: 已載入的 ASR 模型（ASRModelBase 介面）。
        file_path: 音訊檔案路徑。
        config: 應用程式設定。
        cancel_event: 選配的 threading.Event；設起後在下一個檢查點
            （前處理階段邊界／逐段轉錄之間）拋 TranscriptionCancelled。
        on_progress: Optional progress callback, called once on entering each
            stage (conversion, vocal separation, recognition; the remote container
            reports its stages through it) as on_progress(text). The remote
            engine instead calls on_progress(text, run=run) with the container
            run's id, or run=None for the client's own stages. Exceptions are
            swallowed.

    Returns:
        TranscriptResult: 轉錄結果。
    """
    # 遠端引擎（Modal）：原始檔整檔交出去，轉檔與前處理都在雲端做
    if hasattr(model, "transcribe_remote"):
        return model.transcribe_remote(
            file_path, cancel_event=cancel_event, on_progress=on_progress
        )

    logger = get_logger(__name__, config.log_level)

    # 1. 轉換音訊格式（人聲分離開啟時，Demucs 用的 44.1k 高品質中繼檔並行產生）
    logger.info(f"開始處理音訊檔案：{file_path}")
    _report_progress(on_progress, "轉檔", logger)
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-prep")
    hq_future = None
    temp_audio: list[str] = []

    def discard_unused_hq() -> None:
        """背景 44.1k 轉檔的產物若沒被採用（轉檔失敗／早期取消），等它完成後刪掉，不留 600 MB 級殘檔。"""
        if hq_future is None:
            return
        try:
            path = hq_future.result()
        except Exception:
            return  # convert_to_wav_hq 失敗時自己會清掉部分寫入的檔案
        if path not in temp_audio:
            cleanup_temp_files(path)

    if config.enable_vocal_separation:
        from .audio_utils import convert_to_wav_hq

        hq_future = pool.submit(convert_to_wav_hq, file_path)
    try:
        source_wav = convert_to_wav(file_path)
    except BaseException:
        discard_unused_hq()
        pool.shutdown(wait=False)
        raise
    logger.info(f"音訊轉檔耗時：{time.perf_counter() - started:.2f}s")
    is_temp = source_wav != file_path

    # Audio for the engine: the 0.8 vocals + 0.2 original mix when vocal separation
    # passes, otherwise the converted original
    asr_wav = source_wav
    # asr_wav 已算好的語音段落（人聲分離品質檢查的副產品），下游不必再跑 VAD
    speech = None

    try:
        # 轉檔期間可能已被取消：進入昂貴的前處理（Demucs 等）前先檢查
        _check_cancelled(cancel_event)

        # 1.5 人聲分離（可選）；任何失敗都回退原始音訊，不中斷流程
        if config.enable_vocal_separation:
            from .audio_utils import separate_vocals

            logger.info("正在執行人聲分離（Demucs）...")
            _report_progress(on_progress, "人聲分離", logger)
            separation_started = time.perf_counter()
            orig_vad_future = None
            try:
                # Make room for Demucs: MOSS drops its caches and compiled graphs but keeps
                # its weights and process. A sidecar not running yet (cold container) is
                # started in the background after Demucs, overlapping the quality-check VAD.
                if hasattr(model, "release_gpu"):
                    model.release_gpu()

                # Demucs 需要高品質輸入（44.1kHz stereo），不可吃 16k mono
                hq_wav = hq_future.result()
                temp_audio.append(hq_wav)
                # Demucs（GPU 子行程）期間 CPU 閒著：先對原音跑品質檢查用的 VAD。
                # source_wav 與 runner 產出的 orig16 是同一段音訊，只差重取樣路徑。
                # 只在 source_wav 是我們轉出的 16k mono 時才這樣做：使用者直接上傳的 .wav
                # 會原樣回傳，VAD 整檔載入原始取樣率（一小時 48k 立體聲約 1.4 GB RAM）
                # 與 Demucs、常駐 sidecar 同時存在太危險，改回 Demucs 後對 orig16 跑
                if is_temp:
                    orig_vad_future = pool.submit(_detect_speech, source_wav, config)
                mix_path, orig16_path = separate_vocals(
                    hq_wav,
                    config.diar_python,
                    model=config.demucs_model,
                    mix_ratio=config.vocal_mix_ratio,
                )
                temp_audio.extend([mix_path, orig16_path])
                if hasattr(model, "start_in_background"):
                    model.start_in_background()

                # Silero 模型有內部狀態，不可兩條執行緒同時跑：先等原音那次
                try:
                    orig_speech = (
                        orig_vad_future.result()
                        if orig_vad_future is not None
                        else _detect_speech(orig16_path, config)
                    )
                    mix_speech = _detect_speech(mix_path, config)
                except Exception as e:
                    logger.warning(f"分離品質檢查失敗，視為通過：{e}")
                    orig_speech = mix_speech = None
                    catastrophic = False
                else:
                    catastrophic = _separation_catastrophic(
                        sum(s.duration_sec for s in mix_speech),
                        sum(s.duration_sec for s in orig_speech),
                        logger,
                    )

                if catastrophic:
                    logger.warning("人聲分離品質災難門檻觸發，全檔回退原始音訊")
                    # 背景那次是對 source_wav 算的，與 asr_wav 一致才可重用
                    speech = orig_speech if orig_vad_future is not None else None
                else:
                    asr_wav = mix_path
                    speech = mix_speech
            except Exception as e:
                logger.warning(f"人聲分離失敗，改用原始音訊：{e}")
                if orig_vad_future is not None:
                    # cancel() 停不了已開始的工作，而 Silero 模型有內部狀態：
                    # 必須等它做完才能讓下游再跑 VAD。它算的正是 source_wav，直接重用
                    try:
                        speech = orig_vad_future.result()
                    except Exception as vad_err:
                        logger.warning(f"原音 VAD 失敗，交由下游重算：{vad_err}")
            finally:
                logger.info(f"人聲增強階段耗時：{time.perf_counter() - separation_started:.2f}s")

        _check_cancelled(cancel_event)

        # 2. Transcribe: the engine segments the whole file itself and labels speakers
        _report_progress(on_progress, "語音辨識", logger)
        return _transcribe_self_diarizing(
            model, asr_wav, config, cancel_event, speech=speech,
            on_progress=on_progress,
        )

    finally:
        discard_unused_hq()
        pool.shutdown(wait=False)
        if temp_audio:
            cleanup_temp_files(*temp_audio)
        if is_temp:
            cleanup_temp_files(source_wav)
        logger.info(f"轉錄流程結束，總耗時：{time.perf_counter() - started:.2f}s")


def _transcribe_self_diarizing(
    model,
    wav_path: str,
    config: AppConfig,
    cancel_event=None,
    speech=None,
    on_progress=None,
) -> TranscriptResult:
    """The engine (MOSS) segments the whole file and labels speakers itself."""
    logger = get_logger(__name__, config.log_level)

    logger.info("正在執行語音辨識（引擎內建語者分離）...")
    segments: list[ASRSegment] = model.transcribe_long(
        wav_path, cancel_event=cancel_event, speech=speech, on_progress=on_progress
    )
    return result_from_segments(segments, config)


def result_from_segments(segments: list[ASRSegment], config: AppConfig) -> TranscriptResult:
    """
    Build the transcript from speaker-labelled segments (shared by the container
    pipeline and the remote client).

    時間區間是否輸出依 config.enable_timestamps；語者標籤一律輸出。
    沒有段落時回空結果。
    """
    logger = get_logger(__name__, config.log_level)
    if not segments:
        logger.warning("模型未回傳任何段落")
        return TranscriptResult()

    merged_text = _join_texts([s.text for s in segments])
    speakers = {s.speaker for s in segments if s.speaker}
    logger.info(
        f"語音辨識完成：{len(speakers)} 位語者，共 {len(segments)} 個段落"
    )
    formatted_text = _format_transcript_with_timestamps(
        merged_text, segments, include_speakers=True,
        include_timestamps=config.enable_timestamps,
    )
    return TranscriptResult(
        text=merged_text,
        language="zh",
        formatted_text=formatted_text,
        time_stamps=segments,
    )


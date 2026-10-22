"""
轉錄器模組。

整合 ASR 模型、VAD 與音訊工具，提供完整的轉錄流程。
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Optional

from .asr_base import ASRModelBase, ASRResult, ASRSegment
from .audio_utils import convert_to_wav, cleanup_temp_files
from .config import AppConfig
from .diarization import SpeakerSegment, run_diarization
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


# 兩次嘗試皆無結果時，逐字稿保留的標記（不靜默吞掉小聲段）。
# 短於 _MARK_MIN_DURATION_SEC 的空白段不標記——語者換手縫隙的微段
# 本來就常無語音，逐一標記只會洗版
_UNRECOGNIZED_MARK = "[低音量，無法辨識]"
_MARK_MIN_DURATION_SEC = 1.0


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


def _attempt_segment(
    model,
    wav_path: str,
    config: AppConfig,
    start_sec: float,
    end_sec: float,
    pre_pad_sec: float,
    post_pad_sec: float,
    normalize: bool = False,
):
    """擷取段落並轉錄一次（暫存檔用完即刪）。回傳 ASRResult 或 None。"""
    from .vad import extract_segment

    seg_wav = extract_segment(
        wav_path,
        start_sec,
        end_sec,
        pre_pad_sec=pre_pad_sec,
        post_pad_sec=post_pad_sec,
        normalize=normalize,
    )
    offset_sec = max(0.0, start_sec - pre_pad_sec)
    try:
        return _transcribe_single(model, seg_wav, config, offset_sec=offset_sec)
    finally:
        cleanup_temp_files(seg_wav)


def _drop_hallucination(result, logger, label: str):
    """幻覺迴圈段落捨棄並記 log；正常結果原樣返回。"""
    if result and result.text.strip() and _is_hallucination_loop(result.text):
        logger.warning(f"{label} 疑似幻覺迴圈，已捨棄：{result.text[:30]}…")
        return None
    return result


def _transcribe_segment_with_retry(
    model,
    wav_path: str,
    config: AppConfig,
    segments: list,
    index: int,
    base_pad_sec: float,
    logger,
    label: str,
    fallback_wav: str | None = None,
):
    """
    轉錄單一段落；空白或幻覺時重試一次。

    重試策略：
    - 人聲分離開啟（fallback_wav = 原音）：改用原音同時間區段——
      分離造成的資訊遺失，放大已劣化的 stem 救不回來
    - 未分離：同音訊「峰值增益 + 加寬 padding」，補救絕對音量過低

    回傳 ASRResult 或 None（兩次皆無結果，呼叫端應以 _UNRECOGNIZED_MARK 標記）。
    """
    seg = segments[index]

    pre_pad, post_pad = _compute_segment_padding(index, segments, base_pad_sec)
    result = _attempt_segment(
        model, wav_path, config, seg.start_sec, seg.end_sec, pre_pad, post_pad
    )
    result = _drop_hallucination(result, logger, label)
    if result and result.text.strip():
        return result

    retry_source = fallback_wav or wav_path
    retry_label = "原音重試" if fallback_wav else "增益重試"
    wide_pre, wide_post = _compute_segment_padding(index, segments, base_pad_sec * 2)
    result = _attempt_segment(
        model, retry_source, config,
        seg.start_sec, seg.end_sec, wide_pre, wide_post, normalize=True,
    )
    result = _drop_hallucination(result, logger, f"{label}（{retry_label}）")
    if result and result.text.strip():
        logger.info(f"{label} {retry_label}成功")
        return result
    return None


def _compute_segment_padding(
    index: int,
    segments: list,
    pad_sec: float,
) -> tuple[float, float]:
    """
    依相鄰段落間距收斂前後 padding。

    每側 padding 取「與相鄰段落間距的一半」與 pad_sec 的較小值，
    避免 padding 伸進相鄰段落造成交界處重複辨識（語者路徑還會造成語者錯標）。
    首段起點與末段終點不受相鄰段落限制，直接使用 pad_sec。
    """
    seg = segments[index]
    prev_gap_sec = (
        seg.start_sec
        if index == 0
        else max(0.0, seg.start_sec - segments[index - 1].end_sec)
    )
    next_gap_sec = (
        max(0.0, segments[index + 1].start_sec - seg.end_sec)
        if index < len(segments) - 1
        else pad_sec * 2
    )
    pre_pad_sec = min(pad_sec, prev_gap_sec / 2 if index > 0 else pad_sec)
    post_pad_sec = min(pad_sec, next_gap_sec / 2 if index < len(segments) - 1 else pad_sec)
    return pre_pad_sec, post_pad_sec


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
        offset_sec: 時間偏移量（秒），用於段落對齊回原始音檔時間。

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
    cancel_event=None,
    on_progress=None,
) -> TranscriptResult:
    """
    轉錄音訊檔案。

    若啟用語者標籤：以 pyannote 語者段落為單位，逐段送 ASR。
    若未啟用語者標籤但啟用 VAD：以 VAD 段落為單位逐段送 ASR。
    否則：直接整段送 ASR。

    Args:
        model: 已載入的 ASR 模型（ASRModelBase 介面）。
        file_path: 音訊檔案路徑。
        config: 應用程式設定。
        cancel_event: 選配的 threading.Event；設起後在下一個檢查點
            （前處理階段邊界／逐段轉錄之間）拋 TranscriptionCancelled。
        on_progress: 選配的進度回呼 on_progress(text)，進入轉檔、人聲分離、
            語音辨識階段時各呼叫一次（遠端容器用它回報階段）；例外會被吞掉。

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

    # 三路音訊（人聲分離關閉時三者相同）：
    #   asr_wav   → VAD 切段與 ASR（分離開啟時 = 0.8 vocals + 0.2 original 混音）
    #   diar_wav  → 語者分離（一律原音——分離會改變 speaker embedding 依賴的音色）
    #   retry_wav → 逐段回退（分離段空白/幻覺時改用原音同時間區段重試；
    #               只放大已劣化的 stem 救不回分離造成的資訊遺失）
    asr_wav = source_wav
    diar_wav = source_wav
    retry_wav = None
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
                # 讓出 VRAM 給 Demucs：MOSS 有 release_gpu（權重留 GPU，只丟 cache／編譯結果，
                # 不殺行程）；FireRed 等只能 close()，分離完成後在背景重啟，與品質檢查的 VAD 重疊。
                if hasattr(model, "release_gpu"):
                    model.release_gpu()
                elif hasattr(model, "close"):
                    model.close()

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
                    diar_wav = orig16_path
                    retry_wav = orig16_path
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

        # 2. 選擇轉錄策略
        _report_progress(on_progress, "語音辨識", logger)
        if hasattr(model, "transcribe_long"):
            # 自帶切段與語者分離的引擎（MOSS）：整檔交給引擎，
            # 不走 VAD／pyannote 路徑；語者標籤一律輸出
            return _transcribe_self_diarizing(
                model, asr_wav, config, cancel_event, speech=speech,
                on_progress=on_progress,
            )

        if config.enable_speaker_labels:
            # 只把「語者分離」本身包進 try——ASR 階段的錯誤（OOM、磁碟滿等）
            # 不應被吞掉誤判成 diarization 失敗，然後整檔用 VAD 重跑一遍
            speaker_segments = None
            try:
                speaker_segments = run_diarization(
                    diar_wav,
                    device=config.device,
                    hf_token=config.hf_token,
                    diar_python=config.diar_python,
                    merge_gap_sec=config.vad_merge_gap_sec,
                    max_duration_sec=config.vad_max_segment_duration_sec,
                )
            except ValueError as e:
                logger.warning(f"語者標籤功能停用：{e}")
            except Exception as e:
                logger.error(f"語者分離失敗，回退至一般轉錄：{e}")

            _check_cancelled(cancel_event)
            if speaker_segments:
                # 時間戳套用於 asr_wav：分離管線保證 mix 與 original 長度精確對齊
                return _transcribe_with_diarization(
                    model, asr_wav, config, speaker_segments,
                    retry_wav=retry_wav, cancel_event=cancel_event,
                )
            if speaker_segments is not None:
                logger.warning("語者分離未偵測到任何段落，回退至一般轉錄")

        # 回退路徑：語者分離停用或失敗
        if config.enable_vad:
            return _transcribe_with_vad(
                model, asr_wav, config,
                retry_wav=retry_wav, cancel_event=cancel_event, speech=speech,
            )
        else:
            _check_cancelled(cancel_event)
            return _transcribe_direct(model, asr_wav, config)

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
    """引擎自帶語者分離（MOSS）：整檔轉錄後直接組出帶語者標籤的逐字稿。"""
    logger = get_logger(__name__, config.log_level)

    logger.info("正在執行語音辨識（引擎內建語者分離）...")
    segments: list[ASRSegment] = model.transcribe_long(
        wav_path, cancel_event=cancel_event, speech=speech, on_progress=on_progress
    )
    return result_from_segments(segments, config)


def result_from_segments(segments: list[ASRSegment], config: AppConfig) -> TranscriptResult:
    """
    帶語者標籤的段落組成逐字稿（本機 MOSS 與遠端引擎共用）。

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


def _transcribe_with_diarization(
    model: ASRModelBase,
    wav_path: str,
    config: AppConfig,
    speaker_segments: list[SpeakerSegment],
    retry_wav: str | None = None,
    cancel_event=None,
) -> TranscriptResult:
    """以 pyannote 語者段落為單位，逐段擷取音訊並送 ASR。"""
    logger = get_logger(__name__, config.log_level)

    # 逐段轉錄
    all_text_parts = []
    all_time_stamps = []
    detected_language = ""

    for i, seg in enumerate(speaker_segments):
        _check_cancelled(cancel_event)
        logger.info(
            f"正在轉錄語者段落 {i + 1}/{len(speaker_segments)} "
            f"[{seg.speaker}] ({seg.start_sec:.1f}s - {seg.end_sec:.1f}s, "
            f"長度 {seg.duration_sec:.1f}s)"
        )

        # 轉錄（padding 依相鄰段落收斂避免跨語者重複；空白/幻覺自動增益重試）
        result = _transcribe_segment_with_retry(
            model, wav_path, config, speaker_segments, i,
            base_pad_sec=0.2, logger=logger, label=f"語者段落 {i + 1}",
            fallback_wav=retry_wav,
        )

        if result is None:
            # 不靜默吞掉：保留時間戳、語者與標記（微段除外）
            if seg.duration_sec >= _MARK_MIN_DURATION_SEC:
                all_time_stamps.append(
                    ASRSegment(
                        text=_UNRECOGNIZED_MARK,
                        start_time=seg.start_sec,
                        end_time=seg.end_sec,
                        speaker=seg.speaker,
                    )
                )
            continue

        if result and result.text.strip():
            all_text_parts.append(result.text)

            if result.time_stamps:
                # 每個時間戳都帶上語者標籤
                for ts in result.time_stamps:
                    all_time_stamps.append(
                        ASRSegment(
                            text=ts.text,
                            start_time=ts.start_time,
                            end_time=ts.end_time,
                            speaker=seg.speaker,
                        )
                    )
            else:
                # 模型沒回傳細粒度時間戳，用語者段落整段的時間
                all_time_stamps.append(
                    ASRSegment(
                        text=result.text,
                        start_time=seg.start_sec,
                        end_time=seg.end_sec,
                        speaker=seg.speaker,
                    )
                )

            if not detected_language:
                detected_language = result.language

    if not all_text_parts and not all_time_stamps:
        logger.warning("所有語者段落均無辨識結果")
        return TranscriptResult()

    # 3. 合併結果
    merged_text = _join_texts(all_text_parts)

    logger.info(
        f"語音辨識完成，共 {len(speaker_segments)} 個語者段落，"
        f"偵測語言：{detected_language}"
    )

    # 格式化（含語者標籤；時間區間依 ENABLE_TIMESTAMPS）
    formatted_text = _format_transcript_with_timestamps(
        merged_text, all_time_stamps, include_speakers=True,
        include_timestamps=config.enable_timestamps,
    )
    logger.info(f"已產生帶語者標籤的逐字稿，共 {len(all_time_stamps)} 個標記")

    return TranscriptResult(
        text=merged_text,
        language=detected_language,
        formatted_text=formatted_text,
        time_stamps=all_time_stamps,
    )


def _transcribe_direct(
    model: ASRModelBase,
    wav_path: str,
    config: AppConfig,
) -> TranscriptResult:
    """直接轉錄（不使用 VAD）。"""
    logger = get_logger(__name__, config.log_level)

    try:
        import torchaudio

        _info = torchaudio.info(wav_path)
        if _info.num_frames / _info.sample_rate > 120:
            logger.warning(
                "ENABLE_VAD=false 的整檔直送不適合長音檔"
                "（attention 模型 VRAM 隨長度平方成長，可能 OOM 或逾時）"
            )
    except Exception:
        pass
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
    retry_wav: str | None = None,
    cancel_event=None,
    speech=None,
) -> TranscriptResult:
    """使用 VAD 前處理後逐段轉錄；speech 給了（品質檢查已算過）就不再跑 VAD。"""
    logger = get_logger(__name__, config.log_level)

    # 1. VAD 偵測語音段落
    segments = speech if speech is not None else _detect_speech(wav_path, config)
    # VAD 期間被取消：空段落路徑會直接 return，不經逐段迴圈的檢查點，
    # 在此先攔——否則會誤報「未偵測到語音」而非「已取消」
    _check_cancelled(cancel_event)

    if not segments and retry_wav:
        # 保險絲:混音 VAD 全空但原音在手 → 整檔改用原音重來。
        # 無論災難門檻怎麼失誤,「手上有原音卻回報無語音」都不該發生
        logger.warning("混音 VAD 未偵測到語音，整檔改用原音重跑")
        return _transcribe_with_vad(
            model, retry_wav, config, retry_wav=None, cancel_event=cancel_event
        )

    if not segments:
        logger.warning("VAD 未偵測到語音，跳過轉錄")
        return TranscriptResult()

    # 2. 逐段轉錄
    all_text_parts = []
    all_time_stamps = []
    detected_language = ""

    for i, seg in enumerate(segments):
        _check_cancelled(cancel_event)
        logger.info(
            f"正在轉錄語音段落 {i + 1}/{len(segments)} "
            f"({seg.start_sec:.1f}s - {seg.end_sec:.1f}s, "
            f"長度 {seg.duration_sec:.1f}s)"
        )

        # 轉錄（padding 依相鄰段落收斂避免重疊；空白/幻覺自動增益重試）
        result = _transcribe_segment_with_retry(
            model, wav_path, config, segments, i,
            base_pad_sec=0.4, logger=logger, label=f"段落 {i + 1}",
            fallback_wav=retry_wav,
        )

        if result is None:
            # 不靜默吞掉：保留時間戳與標記（微段除外）。
            # 標記也要進純文字——關閉時間戳時輸出走 result.text,
            # 只進 time_stamps 的標記會無聲蒸發
            if seg.duration_sec >= _MARK_MIN_DURATION_SEC:
                all_text_parts.append(_UNRECOGNIZED_MARK)
                all_time_stamps.append(
                    ASRSegment(
                        text=_UNRECOGNIZED_MARK,
                        start_time=seg.start_sec,
                        end_time=seg.end_sec,
                    )
                )
            continue

        if result and result.text.strip():
            all_text_parts.append(result.text)
            if result.time_stamps:
                all_time_stamps.extend(result.time_stamps)
            elif config.enable_timestamps:
                # 模型只回文字沒回時間戳時，以整段 VAD 時間補一筆，
                # 避免這段文字從 formatted_text 中靜默消失
                all_time_stamps.append(
                    ASRSegment(
                        text=result.text,
                        start_time=seg.start_sec,
                        end_time=seg.end_sec,
                    )
                )
            if not detected_language:
                detected_language = result.language

    if not all_text_parts and not all_time_stamps:
        logger.warning("所有段落均無辨識結果")
        return TranscriptResult()

    # 3. 合併結果
    merged_text = _join_texts(all_text_parts)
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

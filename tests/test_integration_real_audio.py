"""端對端整合測試（真模型 + 真音檔）。

取代舊的 test_30s.py / test_transcribe.py——那兩支只有 main()、
pytest 不會收集,且只要不拋例外就印 PASSED,連文字非空都不驗。

預設 SKIP(要 GPU、FireRed 權重與真實音檔),明確要求才跑:

  ASR_INTEGRATION=1 ASR_IT_AUDIO=/path/to/audio.m4a \\
      .venv/bin/python -m pytest tests/test_integration_real_audio.py -s

注意:會啟動自己的 sidecar;與運行中的 bot 同機時請先停 bot,
或設 FIRERED_PORT 避開 8082。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytestmark = pytest.mark.skipif(
    not os.getenv("ASR_INTEGRATION"),
    reason="整合測試需 ASR_INTEGRATION=1（真模型 + 真音檔 + GPU）",
)

_DEFAULT_AUDIO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "clips_5min", "sample_5min.m4a",
)


def test_real_transcription_end_to_end():
    audio = os.getenv("ASR_IT_AUDIO", _DEFAULT_AUDIO)
    if not os.path.isfile(audio):
        pytest.skip(f"測試音檔不存在：{audio}")

    from src.asr_model import load_model
    from src.config import load_config
    from src.transcriber import _UNRECOGNIZED_MARK, transcribe_file

    config = load_config()
    model = load_model(config)
    try:
        result = transcribe_file(model, audio, config)
    finally:
        if hasattr(model, "close"):
            model.close()

    # 內容:剝掉所有失敗標記後仍須有實質文字——多段全滅
    # (每段都變標記)也要被抓到,不只擋單一標記
    assert result.text.strip(), "逐字稿不得為空"
    assert result.text.replace(_UNRECOGNIZED_MARK, "").strip(), \
        "逐字稿不得整份都是失敗標記"

    # 時間戳:單調遞增、每段不超過段長上限(+padding 餘裕)
    stamps = result.time_stamps or []
    assert stamps, "應有時間戳記(ENABLE_TIMESTAMPS 預設開啟)"
    for ts in stamps:
        assert ts.end_time >= ts.start_time
        assert (ts.end_time - ts.start_time) <= (
            config.vad_max_segment_duration_sec + 2.0
        ), f"段長超過上限:{ts.start_time:.1f}-{ts.end_time:.1f}"
    for a, b in zip(stamps, stamps[1:]):
        assert b.start_time >= a.start_time - 1e-6, "時間戳必須單調遞增"

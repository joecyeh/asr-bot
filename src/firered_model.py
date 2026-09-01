"""
FireRedASR2-AED 模型模組（sidecar client）。

本專案測試的 FireRed 組合使用 Python 3.11 / torch 2.7.1，
與主環境（Python 3.10 / torch 2.6.0）不同，故模型跑在獨立環境的
sidecar 行程（sidecar/firered_server.py）。
sidecar 生命週期與請求錯誤分類由 SidecarModel 基底統一處理，
本模組負責：啟動參數、透過 localhost HTTP 轉錄、簡轉繁。
"""

import os

from opencc import OpenCC

from .asr_base import ASRResult
from .config import AppConfig
from .sidecar_client import SidecarModel

_SIDECAR_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sidecar",
    "firered_server.py",
)

_REQUEST_TIMEOUT_SEC = 300


class FireRedASRModel(SidecarModel):
    """FireRedASR2-AED sidecar 封裝。"""

    _display_name = "FireRed"
    _log_filename = "firered_sidecar.log"
    _port_env_name = "FIRERED_PORT"
    # 模型載入（mmap+bf16）實測約 15-60s，冷快取上限放寬
    _startup_timeout_sec = 180

    def __init__(self, config: AppConfig):
        self._cc = OpenCC("s2twp")
        super().__init__(config, config.firered_port)

    def _check_prerequisites(self) -> None:
        cfg = self._config
        for path, desc in [
            (cfg.firered_python, "FIRERED_PYTHON（sidecar Python 直譯器）"),
            (cfg.firered_code_dir, "FIRERED_CODE_DIR（FireRedASR2S 程式碼）"),
            (cfg.firered_model_dir, "FIRERED_MODEL_DIR（模型權重）"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{desc} 不存在：{path}")

    def _sidecar_command(self) -> list[str]:
        cfg = self._config
        return [
            cfg.firered_python,
            _SIDECAR_SCRIPT,
            "--port", str(cfg.firered_port),
            "--code-dir", cfg.firered_code_dir,
            "--model-dir", cfg.firered_model_dir,
        ]

    # ---- ASRModelBase ----

    def _post_transcribe(self, payload: dict) -> str:
        return self._post_json("/transcribe", payload, _REQUEST_TIMEOUT_SEC).get("text", "")

    def transcribe(
        self,
        audio: str,
        language=None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        轉錄音訊檔案。

        無細粒度時間戳（time_stamps=None），由 transcriber 以 VAD 段落時間補。
        """
        self._ensure_alive()
        payload = {"path": os.path.abspath(audio)}
        raw = self._request_with_recovery(lambda: self._post_transcribe(payload))
        text = self._cc.convert(raw).strip() if raw else ""
        return [ASRResult(text=text, language="zh", time_stamps=None)]


def load_firered_model(config: AppConfig) -> FireRedASRModel:
    """啟動 sidecar 並回傳 FireRed 模型封裝。"""
    return FireRedASRModel(config)

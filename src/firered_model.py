"""
FireRedASR2-AED 模型模組（sidecar client）。

FireRed 官方要求 Python ≥3.11 / 較新 torch，與本專案環境（3.10）不相容，
故模型跑在獨立環境的 sidecar 行程（sidecar/firered_server.py），
本模組負責：啟動/監控 sidecar、透過 localhost HTTP 轉錄、簡轉繁。
"""

import atexit
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

from opencc import OpenCC

from .asr_base import ASRModelBase, ASRResult
from .config import AppConfig
from .logger import get_logger

_SIDECAR_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sidecar",
    "firered_server.py",
)

# 模型載入（mmap+bf16）實測約 15-60s，冷快取上限放寬
_STARTUP_TIMEOUT_SEC = 180


class FireRedASRModel(ASRModelBase):
    """FireRedASR2-AED sidecar 封裝。"""

    def __init__(self, config: AppConfig):
        self._config = config
        self._logger = get_logger(__name__, config.log_level)
        self._base_url = f"http://127.0.0.1:{config.firered_port}"
        self._cc = OpenCC("s2twp")
        self._proc: subprocess.Popen | None = None
        self._start_sidecar()
        atexit.register(self.close)

    # ---- sidecar 生命週期 ----

    def _start_sidecar(self) -> None:
        cfg = self._config
        for path, desc in [
            (cfg.firered_python, "FIRERED_PYTHON（sidecar Python 直譯器）"),
            (cfg.firered_code_dir, "FIRERED_CODE_DIR（FireRedASR2S 程式碼）"),
            (cfg.firered_model_dir, "FIRERED_MODEL_DIR（模型權重）"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{desc} 不存在：{path}")

        self._logger.info(
            f"正在啟動 FireRed sidecar（port {cfg.firered_port}）..."
        )
        self._proc = subprocess.Popen(
            [
                cfg.firered_python,
                _SIDECAR_SCRIPT,
                "--port", str(cfg.firered_port),
                "--code-dir", cfg.firered_code_dir,
                "--model-dir", cfg.firered_model_dir,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._wait_healthy()

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_SEC
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"FireRed sidecar 啟動失敗（exit code {self._proc.returncode}），"
                    "請直接執行 sidecar/firered_server.py 檢查錯誤"
                )
            try:
                with urllib.request.urlopen(
                    f"{self._base_url}/health", timeout=5
                ) as r:
                    info = json.load(r)
                    self._logger.info(
                        f"FireRed sidecar 就緒（device={info.get('device')}）✓"
                    )
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        raise TimeoutError(
            f"FireRed sidecar {_STARTUP_TIMEOUT_SEC}s 內未就緒"
        )

    def _ensure_alive(self) -> None:
        """sidecar 死掉時自動重啟一次（如被 OOM-kill）。"""
        if self._proc and self._proc.poll() is None:
            return
        self._logger.warning("FireRed sidecar 已終止，嘗試重新啟動...")
        self._start_sidecar()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    # ---- ASRModelBase ----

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
        payload = json.dumps({"path": os.path.abspath(audio)}).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/transcribe",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = json.load(r).get("text", "")
        except (urllib.error.URLError, OSError):
            # sidecar 可能在請求間死亡：重啟一次再試，仍失敗則往上拋
            self._ensure_alive()
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = json.load(r).get("text", "")

        text = self._cc.convert(raw).strip() if raw else ""
        return [ASRResult(text=text, language="zh", time_stamps=None)]


def load_firered_model(config: AppConfig) -> FireRedASRModel:
    """啟動 sidecar 並回傳 FireRed 模型封裝。"""
    return FireRedASRModel(config)

"""
FireRedASR2-AED 模型模組（sidecar client）。

本專案測試的 FireRed 組合使用 Python 3.11 / torch 2.7.1，
與主環境（Python 3.10 / torch 2.6.0）不同，故模型跑在獨立環境的
sidecar 行程（sidecar/firered_server.py），
本模組負責：啟動/監控 sidecar、透過 localhost HTTP 轉錄、簡轉繁。

生命週期安全設計：
- 啟動前預檢 port：已有人回應 /health 即拒絕啟動（防與孤兒 sidecar 共用）
- /health 回傳 PID，client 核對是否為自己啟動的行程（防假健康）
- 啟動失敗路徑一律回收子行程；kill 後必 wait 收屍
- 錯誤分類：HTTP 4xx/5xx 不重送（讀取錯誤內容直接拋出）；
  timeout/斷線先重啟自己的 sidecar 再重試一次
"""

import atexit
import json
import os
import socket
import subprocess
import tempfile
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
_REQUEST_TIMEOUT_SEC = 300


class FireRedASRModel(ASRModelBase):
    """FireRedASR2-AED sidecar 封裝。"""

    def __init__(self, config: AppConfig):
        self._config = config
        self._logger = get_logger(__name__, config.log_level)
        self._base_url = f"http://127.0.0.1:{config.firered_port}"
        self._cc = OpenCC("s2twp")
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        self._start_sidecar()
        # atexit 由 _start_sidecar／close 配對管理（unregister+register），
        # 避免 /model 反覆切換時 bound method 無上限累積、實例無法回收

    # ---- sidecar 生命週期 ----

    def _probe_health(self, timeout: float = 3.0) -> dict | None:
        """探測 /health；無人回應回 None。"""
        try:
            with urllib.request.urlopen(
                f"{self._base_url}/health", timeout=timeout
            ) as r:
                return json.load(r)
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def _start_sidecar(self) -> None:
        cfg = self._config
        for path, desc in [
            (cfg.firered_python, "FIRERED_PYTHON（sidecar Python 直譯器）"),
            (cfg.firered_code_dir, "FIRERED_CODE_DIR（FireRedASR2S 程式碼）"),
            (cfg.firered_model_dir, "FIRERED_MODEL_DIR（模型權重）"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{desc} 不存在：{path}")

        # port 預檢：已有人回應代表殘留的孤兒 sidecar 或另一個 bot/CLI 實例
        existing = self._probe_health()
        if existing is not None:
            raise RuntimeError(
                f"port {cfg.firered_port} 已有 sidecar 在運作"
                f"（pid={existing.get('pid', '?')}）。"
                "請先終止殘留行程，或以 FIRERED_PORT 指定其他 port。"
            )

        self._logger.info(
            f"正在啟動 FireRed sidecar（port {cfg.firered_port}）..."
        )
        # sidecar 輸出導到 log 檔（啟動失敗時可追查，不再丟進 DEVNULL）；
        # 每次啟動截斷重寫——人聲分離會反覆重啟 sidecar，append 在常駐
        # 容器下會無限成長，而除錯要看的就是最後一次啟動
        log_path = os.path.join(tempfile.gettempdir(), "firered_sidecar.log")
        if self._log_handle:
            self._log_handle.close()
        self._log_handle = open(log_path, "wb")
        self._proc = subprocess.Popen(
            [
                cfg.firered_python,
                _SIDECAR_SCRIPT,
                "--port", str(cfg.firered_port),
                "--code-dir", cfg.firered_code_dir,
                "--model-dir", cfg.firered_model_dir,
            ],
            stdout=self._log_handle,
            stderr=self._log_handle,
        )
        try:
            self._wait_healthy()
        except Exception:
            # 啟動失敗路徑一律回收子行程，不留孤兒
            self._terminate_proc()
            raise
        # 先 unregister 再 register：sidecar 運行期間恆保持恰好一筆註冊
        # （重啟不重複累積），close 時解除（見 close）
        atexit.unregister(self.close)
        atexit.register(self.close)

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_SEC
        log_hint = os.path.join(tempfile.gettempdir(), "firered_sidecar.log")
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"FireRed sidecar 啟動失敗（exit code {self._proc.returncode}），"
                    f"詳見 {log_hint}"
                )
            info = self._probe_health(timeout=5)
            if info is not None:
                # 核對 PID：回應者必須是我們啟動的行程（防孤兒假健康）
                if info.get("pid") != (self._proc.pid if self._proc else None):
                    raise RuntimeError(
                        f"port {self._config.firered_port} 被其他 sidecar 佔用"
                        f"（回應者 pid={info.get('pid')}，"
                        f"本行程 pid={self._proc.pid if self._proc else '?'}）"
                    )
                if info.get("status") == "ok":
                    self._logger.info(
                        f"FireRed sidecar 就緒（device={info.get('device')}）✓"
                    )
                    return
            time.sleep(2)
        raise TimeoutError(
            f"FireRed sidecar {_STARTUP_TIMEOUT_SEC}s 內未就緒，詳見 {log_hint}"
        )

    def _terminate_proc(self) -> None:
        """終止子行程並確實收屍（kill 後必 wait，不留殭屍）。"""
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # SIGKILL 後仍收不到屍(常見於卡在 GPU 驅動的不可中斷
                    # 睡眠):行程可能仍佔著 port 與 VRAM。不可靜默——記下
                    # PID 供人工介入;下次啟動的 port 預檢會擋住共用
                    self._logger.error(
                        f"FireRed sidecar(PID {self._proc.pid})SIGKILL 後 "
                        f"5 秒內未回收,可能仍佔用 port/VRAM;"
                        f"若後續啟動失敗請手動 kill -9 {self._proc.pid}"
                    )
        self._proc = None

    def _restart(self) -> None:
        self._logger.warning("重啟 FireRed sidecar...")
        self._terminate_proc()
        self._start_sidecar()

    def _ensure_alive(self) -> bool:
        """sidecar 死掉時重啟。回傳是否執行了重啟。"""
        if self._proc and self._proc.poll() is None:
            return False
        self._logger.warning("FireRed sidecar 已終止，嘗試重新啟動...")
        self._start_sidecar()
        return True

    def close(self) -> None:
        # finally 保證解除 atexit 引用（讓本實例可被 GC），即使收尾途中
        # 拋例外——否則切換路徑上的 atexit 累積修正會在異常路徑失效；
        # 之後若經 _ensure_alive 重啟，_start_sidecar 會重新註冊
        try:
            self._terminate_proc()
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None
        finally:
            atexit.unregister(self.close)

    # ---- ASRModelBase ----

    def _post_transcribe(self, payload: bytes) -> str:
        req = urllib.request.Request(
            f"{self._base_url}/transcribe",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_SEC) as r:
            return json.load(r).get("text", "")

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

        try:
            raw = self._post_transcribe(payload)
        except urllib.error.HTTPError as e:
            # 確定性的 4xx/5xx（含 OOM 的 503）：重送必然同樣失敗，
            # 讀取 sidecar 回報的錯誤內容直接拋出
            try:
                detail = json.loads(e.read()).get("error", "")
            except Exception:
                detail = ""
            raise RuntimeError(
                f"FireRed sidecar 轉錄失敗（HTTP {e.code}）：{detail or e.reason}"
            ) from e
        except (urllib.error.URLError, OSError, socket.timeout) as e:
            # timeout / 斷線：sidecar 可能卡死或死亡——重啟「自己的」行程再試一次
            reason = getattr(e, "reason", e)
            self._logger.warning(f"sidecar 連線異常（{reason}），重啟後重試一次")
            self._restart()
            raw = self._post_transcribe(payload)

        text = self._cc.convert(raw).strip() if raw else ""
        return [ASRResult(text=text, language="zh", time_stamps=None)]


def load_firered_model(config: AppConfig) -> FireRedASRModel:
    """啟動 sidecar 並回傳 FireRed 模型封裝。"""
    return FireRedASRModel(config)

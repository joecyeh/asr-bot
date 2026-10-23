"""
Shared base for sidecar-backed models (MOSS).

模型跑在獨立 venv 的子行程，主程式透過 localhost HTTP 呼叫；
本模組集中管理 sidecar 的生命週期（啟動／健康檢查／重啟／收屍）
與請求層的錯誤分類，子類別只提供啟動指令、前置檢查與請求本體。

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
import threading
import time
import urllib.error
import urllib.request

from .asr_base import ASRModelBase
from .config import AppConfig
from .logger import get_logger


class SidecarModel(ASRModelBase):
    """localhost HTTP sidecar 的生命週期封裝；子類別實作 transcribe。"""

    # 子類別覆寫：log 顯示名、log 檔名、port 的環境變數名、啟動逾時
    _display_name = "sidecar"
    _log_filename = "sidecar.log"
    _port_env_name = "PORT"
    _startup_timeout_sec = 180
    # 背景啟動執行緒與其失敗原因（見 start_in_background）；
    # 類別層級預設讓未經 __init__ 的實例（測試）也有一致狀態
    _start_thread: threading.Thread | None = None
    _start_error: BaseException | None = None

    def __init__(self, config: AppConfig, port: int):
        self._config = config
        self._logger = get_logger(type(self).__module__, config.log_level)
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        if config.enable_vocal_separation:
            # Start on first use, after Demucs, so the first Demucs run gets an empty
            # GPU; before later runs MOSS gives VRAM back through /release
            self._check_prerequisites()
            self._logger.info(
                f"{self._display_name} 將在人聲增強完成、首次轉錄時載入"
            )
        else:
            self._start_sidecar()
        # _start_sidecar and close pair atexit unregister/register, so restarts do not
        # pile up bound methods that keep the instance alive

    # ---- 子類別介面 ----

    def _check_prerequisites(self) -> None:
        """啟動前檢查直譯器／權重等路徑；缺少時拋 FileNotFoundError。"""

    def _sidecar_command(self) -> list[str]:
        """sidecar 子行程的完整指令列。"""
        raise NotImplementedError

    # ---- sidecar 生命週期 ----

    @property
    def _log_path(self) -> str:
        return os.path.join(tempfile.gettempdir(), self._log_filename)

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
        self._check_prerequisites()

        # port 預檢：已有人回應代表殘留的孤兒 sidecar 或另一個 bot/CLI 實例
        existing = self._probe_health()
        if existing is not None:
            raise RuntimeError(
                f"port {self._port} 已有 sidecar 在運作"
                f"（pid={existing.get('pid', '?')}）。"
                f"請先終止殘留行程，或以 {self._port_env_name} 指定其他 port。"
            )

        self._logger.info(
            f"正在啟動 {self._display_name} sidecar（port {self._port}）..."
        )
        # Sidecar output goes to a log file so a failed start can be traced. It is
        # truncated on every start: debugging needs the latest start, and appending
        # would grow with every restart in a warm container
        if self._log_handle:
            self._log_handle.close()
        self._log_handle = open(self._log_path, "wb")
        self._proc = subprocess.Popen(
            self._sidecar_command(),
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
        deadline = time.monotonic() + self._startup_timeout_sec
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"{self._display_name} sidecar 啟動失敗"
                    f"（exit code {self._proc.returncode}），詳見 {self._log_path}"
                )
            info = self._probe_health(timeout=5)
            if info is not None:
                # 核對 PID：回應者必須是我們啟動的行程（防孤兒假健康）
                if info.get("pid") != (self._proc.pid if self._proc else None):
                    raise RuntimeError(
                        f"port {self._port} 被其他 sidecar 佔用"
                        f"（回應者 pid={info.get('pid')}，"
                        f"本行程 pid={self._proc.pid if self._proc else '?'}）"
                    )
                if info.get("status") == "ok":
                    self._on_ready(info)
                    return
            time.sleep(2)
        raise TimeoutError(
            f"{self._display_name} sidecar {self._startup_timeout_sec}s 內未就緒，"
            f"詳見 {self._log_path}"
        )

    def _on_ready(self, info: dict) -> None:
        """sidecar 就緒時的 log；子類別可覆寫加印額外資訊。"""
        self._logger.info(
            f"{self._display_name} sidecar 就緒（device={info.get('device')}）✓"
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
                        f"{self._display_name} sidecar(PID {self._proc.pid})SIGKILL 後 "
                        f"5 秒內未回收,可能仍佔用 port/VRAM;"
                        f"若後續啟動失敗請手動 kill -9 {self._proc.pid}"
                    )
        self._proc = None

    def _restart(self) -> None:
        self._logger.warning(f"重啟 {self._display_name} sidecar...")
        self._terminate_proc()
        self._start_sidecar()

    def start_in_background(self) -> None:
        """
        在背景執行緒啟動 sidecar，讓載入時間與後續的 CPU 工作（VAD 等）重疊。

        已在跑或已有啟動執行緒時不動作。啟動失敗不在這裡拋——例外存起來，
        由下一次 _ensure_alive 記 warning 後改走同步啟動（沿用原有錯誤路徑）。
        """
        if self._proc and self._proc.poll() is None:
            return
        if self._start_thread is not None:
            return

        def run():
            try:
                self._start_sidecar()
            except BaseException as e:
                self._start_error = e

        self._start_error = None
        self._start_thread = threading.Thread(
            target=run, daemon=True, name=f"{self._display_name}-sidecar-start"
        )
        self._start_thread.start()

    def _join_background_start(self) -> None:
        """等背景啟動結束；失敗只記 warning，呼叫端據 _proc 狀態決定是否同步啟動。"""
        if self._start_thread is None:
            return
        self._start_thread.join()
        self._start_thread = None
        if self._start_error is not None:
            self._logger.warning(
                f"{self._display_name} sidecar 背景啟動失敗：{self._start_error}"
            )
            self._start_error = None

    def _ensure_alive(self) -> bool:
        """sidecar 死掉時重啟。回傳是否執行了重啟。"""
        self._join_background_start()
        if self._proc and self._proc.poll() is None:
            return False
        self._logger.warning(
            f"{self._display_name} sidecar 已終止，嘗試重新啟動..."
        )
        self._start_sidecar()
        return True

    def close(self) -> None:
        # finally drops the atexit reference (so the instance can be collected) even
        # if shutting down raises; a later restart through _ensure_alive registers again
        try:
            self._join_background_start()
            self._terminate_proc()
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None
        finally:
            atexit.unregister(self.close)

    # ---- 請求層 ----

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _request_with_recovery(self, send):
        """
        執行一次請求（send 為無參數 callable），套用共用的錯誤分類：

        - HTTP 4xx/5xx（含 OOM 的 503）：確定性錯誤，重送必然同樣失敗，
          讀取 sidecar 回報的錯誤內容包成 RuntimeError 拋出
        - timeout／斷線：sidecar 可能卡死或死亡——重啟「自己的」行程再試一次
        """
        try:
            return send()
        except urllib.error.HTTPError as e:
            raise self._http_error(e) from e
        except (urllib.error.URLError, OSError, socket.timeout) as e:
            reason = getattr(e, "reason", e)
            self._logger.warning(f"sidecar 連線異常（{reason}），重啟後重試一次")
            self._restart()
            try:
                return send()
            except urllib.error.HTTPError as e2:
                raise self._http_error(e2) from e2

    def _http_error(self, e: urllib.error.HTTPError) -> RuntimeError:
        try:
            body = json.loads(e.read())
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        return self._make_http_error(e.code, body, e.reason)

    def _make_http_error(self, code: int, body: dict, reason) -> RuntimeError:
        """由 sidecar 的錯誤回應組出例外；子類別可依 body 內容分類。"""
        return RuntimeError(
            f"{self._display_name} sidecar 轉錄失敗（HTTP {code}）："
            f"{body.get('error') or reason}"
        )

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.firered_model import FireRedASRModel


class _StuckProc:
    """terminate/kill 都殺不死的子行程(如卡在不可中斷睡眠)。"""

    pid = 9999

    def poll(self):
        return None  # 永遠活著

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        raise subprocess.TimeoutExpired(cmd="sidecar", timeout=timeout)


class _SpyLogger:
    def __init__(self):
        self.errors = []

    def error(self, msg, *a, **k):
        self.errors.append(str(msg))

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


def test_terminate_proc_logs_error_when_kill_fails():
    """SIGKILL 後仍收不到屍不得靜默:要記 error(含 PID)供人工介入。"""
    model = FireRedASRModel.__new__(FireRedASRModel)
    model._proc = _StuckProc()
    model._logger = _SpyLogger()

    model._terminate_proc()  # 不得拋例外

    assert model._proc is None  # 簿記照常清空(下次啟動走 port 預檢把關)
    assert any("9999" in e for e in model._logger.errors)


def test_transcribe_restarts_sidecar_after_idle_close(tmp_path):
    """idle close 把 _proc 清空後，下一次轉錄必須自動啟動並成功回傳。"""

    class _CC:
        @staticmethod
        def convert(text):
            return text

    audio = tmp_path / "next.wav"
    audio.write_bytes(b"audio")
    model = FireRedASRModel.__new__(FireRedASRModel)
    model._proc = None
    model._logger = _SpyLogger()
    model._cc = _CC()
    starts = []

    def start_sidecar():
        starts.append(True)
        model._proc = type("_AliveProc", (), {"poll": lambda self: None})()

    model._start_sidecar = start_sidecar
    model._post_transcribe = lambda payload: "重新載入成功"

    result = model.transcribe(str(audio))

    assert starts == [True]
    assert result[0].text == "重新載入成功"

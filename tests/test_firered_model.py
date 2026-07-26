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

import pytest


@pytest.fixture(autouse=True)
def _default_engine_env(monkeypatch):
    """測試不可依賴主 checkout 的 .env(load_dotenv 會向上層目錄搜尋)。"""
    monkeypatch.setenv("ASR_ENGINE", "firered")

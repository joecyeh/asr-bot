import pytest


@pytest.fixture(autouse=True)
def _default_engine_env(monkeypatch):
    """Tests must not depend on the main checkout's .env (load_dotenv searches parent directories)."""
    monkeypatch.setenv("ASR_ENGINE", "modal")

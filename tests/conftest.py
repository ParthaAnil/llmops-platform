import pytest

from app.config import Settings
from app.gateway import Gateway
from app.providers import MockProvider
from app.store import Store


@pytest.fixture
def settings(tmp_path):
    return Settings(provider="mock", db_path=str(tmp_path / "test.db"),
                    mock_latency_scale=0.0, mock_failure_rate=0.0)


@pytest.fixture
def gateway(settings):
    return Gateway(MockProvider(settings, seed=1), Store(settings.db_path), settings)

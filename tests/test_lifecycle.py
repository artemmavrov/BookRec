import json
import os
import subprocess
import sys
from importlib.metadata import version

import asyncpg
import pytest
from structlog.testing import capture_logs

from bookrec.config import Settings
from bookrec.db import create_pool
from bookrec.main import app, create_inspector, create_producer_broker, lifespan
from tests.conftest import FakeInspector, FakePool, FakeProducerBroker


async def test_lifespan_creates_and_closes_resources(
    monkeypatch: pytest.MonkeyPatch,
    pool: FakePool,
    inspector: FakeInspector,
    producer_broker: FakeProducerBroker,
) -> None:
    received = {}

    async def fake_create_pool(dsn: str) -> FakePool:
        received["dsn"] = dsn
        return pool

    monkeypatch.setattr("bookrec.main.create_pool", fake_create_pool)
    monkeypatch.setattr("bookrec.main.create_inspector", lambda _settings: inspector)
    monkeypatch.setattr(
        "bookrec.main.create_producer_broker",
        lambda _settings, **_kwargs: producer_broker,
    )

    async with lifespan(app):
        assert app.state.pool is pool
        assert pool.schema_initialized
        assert inspector.started
        assert producer_broker.started
        assert not pool.closed

    assert pool.closed
    assert inspector.closed
    assert producer_broker.stopped
    assert received["dsn"] == "postgresql://user:secret@localhost:5432/test"


async def test_lifespan_logs_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    pool: FakePool,
    inspector: FakeInspector,
    producer_broker: FakeProducerBroker,
) -> None:
    async def fake_create_pool(dsn: str) -> FakePool:
        return pool

    monkeypatch.setattr("bookrec.main.create_pool", fake_create_pool)
    monkeypatch.setattr("bookrec.main.create_inspector", lambda _settings: inspector)
    monkeypatch.setattr(
        "bookrec.main.create_producer_broker",
        lambda _settings, **_kwargs: producer_broker,
    )

    with capture_logs() as logs:
        async with lifespan(app):
            pass

    events = [log["event"] for log in logs]
    assert events == [
        "app_starting",
        "db_pool_created",
        "kafka_connected",
        "app_stopping",
        "kafka_closed",
        "db_pool_closed",
    ]
    assert logs[0]["version"] == version("bookrec")
    assert "secret" not in str(logs)


def test_default_kafka_factories_construct_instances() -> None:
    settings = Settings()
    inspector = create_inspector(settings)
    broker = create_producer_broker(settings)

    assert inspector is not None
    assert broker is not None


async def test_create_pool_is_lazy_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    received = {}

    async def fake_asyncpg_create_pool(dsn: str, **kwargs: int) -> str:
        received["dsn"] = dsn
        received.update(kwargs)
        return "pool"

    monkeypatch.setattr(asyncpg, "create_pool", fake_asyncpg_create_pool)

    result = await create_pool("postgresql://u:p@h:5432/d")

    assert result == "pool"
    assert received == {"dsn": "postgresql://u:p@h:5432/d", "min_size": 0, "max_size": 5}


def test_logging_is_configured_on_import() -> None:
    code = (
        "import logging; import bookrec.main; "
        "logging.getLogger('uvicorn.error').info('Started server process')"
    )
    env = {**os.environ, "BOOKREC_DATABASE_DSN": "postgresql://u:p@h:5432/d"}

    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )

    entry = json.loads(result.stdout.strip().splitlines()[-1])
    assert entry["message"] == "Started server process"
    assert entry["logger"] == "uvicorn.error"

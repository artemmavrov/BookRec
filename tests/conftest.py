import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest
import structlog

from bookrec.backpressure import BackpressureGate, QueueSnapshot
from bookrec.config import get_settings
from bookrec.main import app
from bookrec.repository import TaskRepository


class FakePool:
    def __init__(
        self,
        version: str = "16.0",
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.version = version
        self.error = error
        self.delay = delay
        self.closed = False
        self.schema_initialized = False
        self.tasks: dict[UUID, dict[str, Any]] = {}

    async def _maybe_fail(self) -> None:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error

    async def execute(self, query: str, *args: Any) -> str:
        await self._maybe_fail()
        normalized = " ".join(query.split())
        if normalized.startswith("CREATE TABLE"):
            self.schema_initialized = True
            return "CREATE TABLE"
        if normalized.startswith("INSERT INTO inference_tasks (task_id, user_id, k, status"):
            task_id, user_id, k, created_at = args
            if task_id in self.tasks:
                raise ValueError(f"Duplicate task_id {task_id}")
            self.tasks[task_id] = {
                "task_id": task_id,
                "user_id": user_id,
                "k": k,
                "status": "PENDING",
                "model_version": None,
                "recommendations": None,
                "error": None,
                "created_at": created_at,
                "completed_at": None,
                "processing_time_ms": None,
            }
            return "INSERT 0 1"
        if normalized.startswith("DELETE FROM inference_tasks"):
            (task_id,) = args
            existing = self.tasks.get(task_id)
            if existing is not None and existing["status"] == "PENDING":
                del self.tasks[task_id]
            return "DELETE 1"
        raise AssertionError(f"Unexpected execute query: {normalized}")

    async def fetchval(self, query: str, *args: Any) -> Any:
        await self._maybe_fail()
        normalized = " ".join(query.split())
        if normalized == "SHOW server_version":
            return self.version
        if normalized.startswith("SELECT status IN ('COMPLETED', 'FAILED')"):
            (task_id,) = args
            row = self.tasks.get(task_id)
            if row is None:
                return False
            return row["status"] in ("COMPLETED", "FAILED")
        if normalized.startswith("INSERT INTO inference_tasks") and "'COMPLETED'" in normalized:
            task_id, user_id, k, model_version, recommendations_json, created_at, elapsed_ms = args
            existing = self.tasks.get(task_id)
            if existing is not None and existing["status"] != "PENDING":
                return None
            self.tasks[task_id] = {
                "task_id": task_id,
                "user_id": user_id,
                "k": k,
                "status": "COMPLETED",
                "model_version": model_version,
                "recommendations": recommendations_json,
                "error": None,
                "created_at": existing["created_at"] if existing else created_at,
                "completed_at": datetime.now(UTC),
                "processing_time_ms": elapsed_ms,
            }
            return task_id
        if normalized.startswith("INSERT INTO inference_tasks") and "'FAILED'" in normalized:
            task_id, user_id, k, error, created_at = args
            existing = self.tasks.get(task_id)
            if existing is not None and existing["status"] != "PENDING":
                return None
            self.tasks[task_id] = {
                "task_id": task_id,
                "user_id": user_id,
                "k": k,
                "status": "FAILED",
                "model_version": None,
                "recommendations": None,
                "error": error,
                "created_at": existing["created_at"] if existing else created_at,
                "completed_at": datetime.now(UTC),
                "processing_time_ms": None,
            }
            return task_id
        raise AssertionError(f"Unexpected fetchval query: {normalized}")

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        await self._maybe_fail()
        (task_id,) = args
        row = self.tasks.get(task_id)
        return dict(row) if row is not None else None

    async def close(self) -> None:
        self.closed = True


class FakeInspector:
    def __init__(
        self,
        lag: int = 0,
        active_consumers: int = 4,
        version: str = "2.6.0",
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.lag = lag
        self.active_consumers = active_consumers
        self.version = version
        self.error = error
        self.delay = delay
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def snapshot(self) -> QueueSnapshot:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return QueueSnapshot(
            lag=self.lag,
            end_offset=self.lag,
            committed_offset=0,
            active_consumers=self.active_consumers,
        )

    async def broker_version(self) -> str:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.version


class FakeProducerBroker:
    def __init__(
        self,
        error: Exception | None = None,
        delay: float = 0.0,
        inspector: FakeInspector | None = None,
    ) -> None:
        self.error = error
        self.delay = delay
        self.inspector = inspector
        self.started = False
        self.stopped = False
        self.published: list[dict[str, Any]] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def publish(
        self,
        message: bytes,
        topic: str = "",
        *,
        key: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        self.published.append(
            {
                "message": message,
                "topic": topic,
                "key": key,
                "headers": headers or {},
            }
        )
        if self.inspector is not None:
            self.inspector.lag += 1


class FakeModel:
    def __init__(self, version: str = "2", alias: str = "champion") -> None:
        self.name = "bookrec-recommender"
        self.version = version
        self.alias = alias
        self.calls: list[tuple[int, int]] = []

    def predict_sync(
        self,
        user_id: int,
        k: int,
        inference_delay_seconds: float,
    ) -> list[dict[str, Any]]:
        started = time.perf_counter()
        self.calls.append((user_id, k))
        items = [
            {
                "user_id": user_id,
                "rank": rank,
                "book_id": 100 + rank,
                "title": f"Book {rank}",
                "authors": "Author",
                "score": round(1.0 / rank, 4),
                "cold_start": user_id < 0,
            }
            for rank in range(1, k + 1)
        ]
        remaining = inference_delay_seconds - (time.perf_counter() - started)
        if remaining > 0:
            threading.Event().wait(remaining)
        return items


@pytest.fixture(autouse=True)
def settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("BOOKREC_DATABASE_DSN", "postgresql://user:secret@localhost:5432/test")
    monkeypatch.setenv("BOOKREC_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    monkeypatch.setenv("BOOKREC_MAX_QUEUE_DEPTH", "40")
    monkeypatch.setenv("BOOKREC_WORKER_CONCURRENCY", "4")
    monkeypatch.setenv("BOOKREC_PREFETCH_COUNT", "4")
    monkeypatch.setenv("BOOKREC_INFERENCE_DELAY_SECONDS", "0.4")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def isolate_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    root.handlers = handlers
    root.setLevel(level)
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


def read_logs(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    lines = capsys.readouterr().out.splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture
def pool() -> FakePool:
    return FakePool()


@pytest.fixture
def inspector() -> FakeInspector:
    return FakeInspector()


@pytest.fixture
def producer_broker(inspector: FakeInspector) -> FakeProducerBroker:
    return FakeProducerBroker(inspector=inspector)


@pytest.fixture
async def client(
    pool: FakePool,
    inspector: FakeInspector,
    producer_broker: FakeProducerBroker,
) -> AsyncIterator[httpx.AsyncClient]:
    settings = get_settings()
    app.state.pool = pool
    app.state.repository = TaskRepository(pool)
    app.state.inspector = inspector
    app.state.broker = producer_broker
    app.state.gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=settings.max_queue_depth,
        worker_concurrency=settings.worker_concurrency,
        inference_delay_seconds=settings.inference_delay_seconds,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client

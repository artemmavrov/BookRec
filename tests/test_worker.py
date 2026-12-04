import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from faststream.kafka import KafkaMessage, TestKafkaBroker

from bookrec.config import WorkerSettings
from bookrec.repository import TaskRepository
from bookrec.schemas import TaskMessage
from bookrec.worker import (
    WorkerRuntime,
    build_worker_broker,
    create_worker_app,
    parse_attempt,
)
from tests.conftest import FakeModel, FakePool


def make_worker_settings(**overrides: Any) -> WorkerSettings:
    defaults: dict[str, Any] = {
        "database_dsn": "postgresql://user:secret@localhost:5432/test",
        "kafka_bootstrap_servers": "localhost:9092",
        "kafka_tasks_topic": "bookrec.tasks",
        "kafka_dlq_topic": "bookrec.tasks.dlq",
        "kafka_consumer_group": "bookrec-workers",
        "kafka_num_partitions": 4,
        "worker_concurrency": 2,
        "prefetch_count": 2,
        "inference_delay_seconds": 0.0,
        "max_retries": 2,
        "retry_backoff_seconds": 0.0,
    }
    defaults.update(overrides)
    return WorkerSettings(**defaults)


def test_parse_attempt_handles_missing_bytes_and_invalid_headers() -> None:
    assert parse_attempt({}) == 0
    assert parse_attempt({"x-attempt": b"3"}) == 3
    assert parse_attempt({"x-attempt": "invalid"}) == 0
    assert parse_attempt({"x-attempt": "-5"}) == 0


async def test_worker_processes_task_via_test_kafka_broker(pool: FakePool) -> None:
    settings = make_worker_settings()
    repository = TaskRepository(pool)
    model = FakeModel(version="3")
    executor = ThreadPoolExecutor(max_workers=2)
    holder: dict[str, WorkerRuntime] = {}
    broker, _ = build_worker_broker(settings, lambda: holder["runtime"])
    runtime = WorkerRuntime(
        settings=settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=broker,
    )
    holder["runtime"] = runtime

    task_id = uuid4()
    message = TaskMessage(
        task_id=task_id,
        user_id=4543,
        k=3,
        created_at=datetime.now(UTC),
    )

    try:
        async with TestKafkaBroker(broker) as test_broker:
            await test_broker.publish(
                message.model_dump_json().encode("utf-8"),
                topic=settings.kafka_tasks_topic,
            )

        stored = await repository.get_task(task_id)
        assert stored is not None
        assert stored.status == "COMPLETED"
        assert stored.model_version == "3"
        assert stored.recommendations is not None
        assert len(stored.recommendations) == 3
        assert model.calls == [(4543, 3)]
        assert runtime.processed_total == 1
    finally:
        executor.shutdown(wait=True)


async def test_worker_is_idempotent_on_duplicate_delivery(pool: FakePool) -> None:
    settings = make_worker_settings()
    repository = TaskRepository(pool)
    model = FakeModel(version="2")
    executor = ThreadPoolExecutor(max_workers=2)
    holder: dict[str, WorkerRuntime] = {}
    broker, _ = build_worker_broker(settings, lambda: holder["runtime"])
    runtime = WorkerRuntime(
        settings=settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=broker,
    )
    holder["runtime"] = runtime

    task_id = uuid4()
    payload = (
        TaskMessage(
            task_id=task_id,
            user_id=101,
            k=2,
            created_at=datetime.now(UTC),
        )
        .model_dump_json()
        .encode("utf-8")
    )

    try:
        async with TestKafkaBroker(broker) as test_broker:
            await test_broker.publish(payload, topic=settings.kafka_tasks_topic)
            first_completed_at = pool.tasks[task_id]["completed_at"]
            await test_broker.publish(payload, topic=settings.kafka_tasks_topic)

        assert len(pool.tasks) == 1
        assert model.calls == [(101, 2)]
        assert pool.tasks[task_id]["completed_at"] == first_completed_at
    finally:
        executor.shutdown(wait=True)


async def test_worker_retries_and_routes_poison_messages_to_dlq(pool: FakePool) -> None:
    settings = make_worker_settings(max_retries=2, retry_backoff_seconds=0.005)
    repository = TaskRepository(pool)
    model = FakeModel()
    executor = ThreadPoolExecutor(max_workers=2)
    holder: dict[str, WorkerRuntime] = {}
    broker, _ = build_worker_broker(settings, lambda: holder["runtime"])
    dlq_received: list[tuple[bytes, dict[str, Any]]] = []

    @broker.subscriber(settings.kafka_dlq_topic)
    async def capture_dlq(msg: KafkaMessage) -> None:
        dlq_received.append((msg.body, dict(msg.headers)))

    runtime = WorkerRuntime(
        settings=settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=broker,
    )
    holder["runtime"] = runtime

    failing_id = uuid4()
    failing_task = TaskMessage(
        task_id=failing_id,
        user_id=500,
        k=2,
        created_at=datetime.now(UTC),
        simulate_failure=True,
    )

    try:
        async with TestKafkaBroker(broker) as test_broker:
            await test_broker.publish(b"{malformed-json", topic=settings.kafka_tasks_topic)
            await test_broker.publish(
                failing_task.model_dump_json().encode("utf-8"),
                topic=settings.kafka_tasks_topic,
            )

        assert runtime.retried_total == 4
        assert runtime.dlq_total == 2
        assert len(dlq_received) == 2
        assert dlq_received[0][0] == b"{malformed-json"
        assert dlq_received[0][1]["x-attempts"] == "3"
        assert dlq_received[1][1]["x-error-type"] == "RuntimeError"

        stored_failed = await repository.get_task(failing_id)
        assert stored_failed is not None
        assert stored_failed.status == "FAILED"
        assert stored_failed.error is not None
    finally:
        executor.shutdown(wait=True)


async def test_worker_loads_model_once_by_alias_and_keeps_event_loop_responsive(
    monkeypatch: pytest.MonkeyPatch,
    pool: FakePool,
) -> None:
    settings = make_worker_settings(inference_delay_seconds=0.25, worker_concurrency=2)
    model = FakeModel(version="7", alias="champion")
    load_calls: list[tuple[str, str, str]] = []

    def loader(uri: str, name: str, alias: str) -> FakeModel:
        load_calls.append((uri, name, alias))
        return model

    async def fake_create_pool(dsn: str, max_size: int = 5) -> FakePool:
        assert dsn == settings.database_dsn
        assert max_size >= 4
        return pool

    monkeypatch.setattr("bookrec.worker.create_pool", fake_create_pool)
    captured_brokers: list[Any] = []
    original_build = build_worker_broker

    def wrapped_build(cfg: WorkerSettings, getter: Any, **kwargs: Any) -> tuple[Any, Any]:
        br, sub = original_build(cfg, getter, **kwargs)
        captured_brokers.append(br)
        return br, sub

    monkeypatch.setattr("bookrec.worker.build_worker_broker", wrapped_build)
    worker_app = create_worker_app(settings=settings, model_loader=loader)
    (broker,) = captured_brokers

    async with (
        TestKafkaBroker(broker) as test_broker,
        worker_app.router.lifespan_context(worker_app),
    ):
        assert load_calls == [("http://localhost:5000", "bookrec-recommender", "champion")]
        transport = httpx.ASGITransport(app=worker_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://worker") as http_client:
            t1 = TaskMessage(task_id=uuid4(), user_id=1, k=2, created_at=datetime.now(UTC))
            t2 = TaskMessage(task_id=uuid4(), user_id=2, k=2, created_at=datetime.now(UTC))

            pub_task = asyncio.create_task(
                test_broker.publish(
                    t1.model_dump_json().encode("utf-8"), topic=settings.kafka_tasks_topic
                )
            )
            await asyncio.sleep(0.04)

            ping_started = time.perf_counter()
            health = await http_client.get("/healthz")
            ping_elapsed = time.perf_counter() - ping_started

            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["model_version"] == "7"
            assert ping_elapsed < 0.1

            await pub_task
            await test_broker.publish(
                t2.model_dump_json().encode("utf-8"), topic=settings.kafka_tasks_topic
            )

        assert len(load_calls) == 1
        assert len(model.calls) == 2


async def test_worker_ignores_messages_once_draining(pool: FakePool) -> None:
    settings = make_worker_settings()
    repository = TaskRepository(pool)
    model = FakeModel()
    executor = ThreadPoolExecutor(max_workers=1)
    holder: dict[str, WorkerRuntime] = {}
    broker, subscriber = build_worker_broker(settings, lambda: holder["runtime"])
    runtime = WorkerRuntime(
        settings=settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=broker,
    )
    holder["runtime"] = runtime
    await runtime.drain(subscriber=subscriber, timeout_seconds=1.0)

    msg = TaskMessage(task_id=uuid4(), user_id=9, k=2, created_at=datetime.now(UTC))
    try:
        async with TestKafkaBroker(broker) as test_broker:
            await test_broker.publish(
                msg.model_dump_json().encode("utf-8"),
                topic=settings.kafka_tasks_topic,
            )
        assert pool.tasks == {}
        assert model.calls == []
    finally:
        executor.shutdown(wait=True)

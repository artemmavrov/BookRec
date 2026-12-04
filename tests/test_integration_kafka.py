import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from aiokafka import AIOKafkaConsumer
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testcontainers.kafka import KafkaContainer
from testcontainers.postgres import PostgresContainer

from bookrec.config import SourceSettings, WorkerSettings, get_settings
from bookrec.main import create_app, lifespan
from bookrec.schemas import TaskMessage
from bookrec.source import run_source
from bookrec.telemetry import setup_telemetry
from bookrec.worker import create_worker_app
from tests.conftest import FakeModel


@pytest.fixture(scope="module")
def infra_containers() -> Iterator[tuple[str, str]]:
    with (
        PostgresContainer("postgres:16", driver=None) as pg,
        KafkaContainer("confluentinc/cp-kafka:7.6.1").with_kraft() as kafka,
    ):
        yield pg.get_connection_url(), kafka.get_bootstrap_server()


@pytest.mark.integration
async def test_queue_overflow_backpressure_dlq_and_idempotency_on_real_kafka(
    infra_containers: tuple[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pg_dsn, kafka_bootstrap = infra_containers
    tasks_topic = f"bookrec.tasks.{uuid4().hex[:8]}"
    dlq_topic = f"{tasks_topic}.dlq"
    group_id = f"bookrec-workers-{uuid4().hex[:8]}"
    max_depth = 4

    monkeypatch.setenv("BOOKREC_DATABASE_DSN", pg_dsn)
    monkeypatch.setenv("BOOKREC_KAFKA_BOOTSTRAP_SERVERS", kafka_bootstrap)
    monkeypatch.setenv("BOOKREC_KAFKA_TASKS_TOPIC", tasks_topic)
    monkeypatch.setenv("BOOKREC_KAFKA_DLQ_TOPIC", dlq_topic)
    monkeypatch.setenv("BOOKREC_KAFKA_CONSUMER_GROUP", group_id)
    monkeypatch.setenv("BOOKREC_KAFKA_NUM_PARTITIONS", "4")
    monkeypatch.setenv("BOOKREC_MAX_QUEUE_DEPTH", str(max_depth))
    monkeypatch.setenv("BOOKREC_WORKER_CONCURRENCY", "2")
    monkeypatch.setenv("BOOKREC_PREFETCH_COUNT", "2")
    monkeypatch.setenv("BOOKREC_INFERENCE_DELAY_SECONDS", "0.2")
    get_settings.cache_clear()

    span_exporter = InMemorySpanExporter()
    api_telemetry = setup_telemetry(
        default_service_name="bookrec-api",
        instance_id="api-it",
        span_processors=[SimpleSpanProcessor(span_exporter)],
        set_global=False,
        instrument_db=False,
    )
    worker_telemetry = setup_telemetry(
        default_service_name="bookrec-worker",
        instance_id="worker-it",
        span_processors=[SimpleSpanProcessor(span_exporter)],
        set_global=False,
        instrument_db=False,
    )
    source_telemetry = setup_telemetry(
        default_service_name="bookrec-source",
        instance_id="source-it",
        span_processors=[SimpleSpanProcessor(span_exporter)],
        set_global=False,
        instrument_db=False,
    )

    api_app = create_app(telemetry=api_telemetry)
    accepted_ids: list[UUID] = []
    async with lifespan(api_app):
        transport = httpx.ASGITransport(app=api_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as api_client:
            for idx in range(max_depth):
                resp = await api_client.post("/api/v1/tasks", json={"user_id": 100 + idx, "k": 3})
                assert resp.status_code == 202
                accepted_ids.append(UUID(resp.json()["task_id"]))

            overflow_responses = await asyncio.gather(
                api_client.post("/api/v1/tasks", json={"user_id": 901, "k": 3}),
                api_client.post("/api/v1/tasks", json={"user_id": 902, "k": 3}),
            )
            for rejected in overflow_responses:
                assert rejected.status_code == 503
                assert int(rejected.headers["Retry-After"]) >= 1

            snap = await api_app.state.inspector.snapshot()
            assert snap.lag == max_depth

    verify_conn = await asyncpg.connect(pg_dsn)
    try:
        pending_count = await verify_conn.fetchval(
            "SELECT COUNT(*) FROM inference_tasks WHERE status = 'PENDING'"
        )
        assert pending_count == max_depth

        worker_settings = WorkerSettings(
            database_dsn=pg_dsn,
            kafka_bootstrap_servers=kafka_bootstrap,
            kafka_tasks_topic=tasks_topic,
            kafka_dlq_topic=dlq_topic,
            kafka_consumer_group=group_id,
            kafka_num_partitions=4,
            worker_concurrency=2,
            prefetch_count=2,
            inference_delay_seconds=0.2,
            max_retries=1,
            retry_backoff_seconds=0.05,
        )
        model = FakeModel(version="2", alias="champion")
        worker_app = create_worker_app(
            settings=worker_settings,
            model_loader=lambda _uri, _name, _alias: model,
            telemetry=worker_telemetry,
        )

        csv_path = tmp_path / "batch.csv"
        csv_rows = "\n".join(f"{2000 + i},1,5" for i in range(6))
        csv_path.write_text(f"user_id,book_id,rating\n{csv_rows}\n", encoding="utf-8")

        source_settings = SourceSettings(
            kafka_bootstrap_servers=kafka_bootstrap,
            kafka_tasks_topic=tasks_topic,
            kafka_dlq_topic=dlq_topic,
            kafka_consumer_group=group_id,
            kafka_num_partitions=4,
            max_queue_depth=max_depth,
            worker_concurrency=2,
            prefetch_count=2,
            inference_delay_seconds=0.2,
            source_file=csv_path,
            source_limit=6,
            backoff_base_seconds=0.03,
            backoff_max_seconds=0.15,
        )

        observed_depths: list[int] = []
        async with worker_app.router.lifespan_context(worker_app):
            summary = await run_source(
                settings=source_settings,
                on_publish=lambda _n, _t, depth, _w: observed_depths.append(depth),
                telemetry=source_telemetry,
            )
            assert summary.published == 6
            assert summary.backoff_events >= 1
            assert max(observed_depths) < max_depth

            deadline = asyncio.get_running_loop().time() + 15.0
            while asyncio.get_running_loop().time() < deadline:
                done_count = await verify_conn.fetchval(
                    "SELECT COUNT(*) FROM inference_tasks WHERE status = 'COMPLETED'"
                )
                if done_count == max_depth + 6:
                    break
                await asyncio.sleep(0.1)
            assert done_count == max_depth + 6

            dup_task = TaskMessage(
                task_id=accepted_ids[0],
                user_id=100,
                k=3,
                created_at=datetime.now(UTC),
            )
            await worker_app.state.broker.publish(
                dup_task.model_dump_json().encode("utf-8"),
                topic=tasks_topic,
            )
            await worker_app.state.broker.publish(
                b"corrupted-json-payload",
                topic=tasks_topic,
            )

            dlq_consumer = AIOKafkaConsumer(
                dlq_topic,
                bootstrap_servers=kafka_bootstrap,
                auto_offset_reset="earliest",
            )
            await dlq_consumer.start()
            try:
                dlq_msg = await asyncio.wait_for(dlq_consumer.getone(), timeout=10.0)
                assert dlq_msg.value == b"corrupted-json-payload"
                header_map = {k: v.decode("utf-8") for k, v in dlq_msg.headers}
                assert header_map["x-attempts"] == "2"
            finally:
                await dlq_consumer.stop()

            total_rows = await verify_conn.fetchval("SELECT COUNT(*) FROM inference_tasks")
            assert total_rows == max_depth + 6

        spans = span_exporter.get_finished_spans()
        api_task_traces = {
            s.attributes["bookrec.task_id"]: s.context.trace_id
            for s in spans
            if s.name == "POST /api/v1/tasks" and "bookrec.task_id" in s.attributes
        }
        inference_traces = {
            s.attributes["bookrec.task_id"]: s.context.trace_id
            for s in spans
            if s.name == "inference" and "bookrec.task_id" in s.attributes
        }
        assert len(api_task_traces) == max_depth
        for tid, expected_trace_id in api_task_traces.items():
            assert inference_traces[tid] == expected_trace_id
    finally:
        api_telemetry.shutdown()
        worker_telemetry.shutdown()
        source_telemetry.shutdown()
        await verify_conn.close()

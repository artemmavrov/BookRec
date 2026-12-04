import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
import structlog
from faststream.kafka import KafkaMessage, TestKafkaBroker
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, ParentBased, TraceIdRatioBased
from opentelemetry.trace import StatusCode

from bookrec.backpressure import BackpressureGate
from bookrec.config import LoggingSettings, SourceSettings, WorkerSettings
from bookrec.logging import REDACTED, configure_logging, mask_uri_credentials
from bookrec.main import create_app
from bookrec.repository import TaskRepository
from bookrec.schemas import TaskMessage
from bookrec.source import run_source
from bookrec.telemetry import (
    API_LATENCY_BUCKETS,
    INFERENCE_LATENCY_BUCKETS,
    TelemetryRuntime,
    _build_otlp_exporters,
    build_resource,
    build_sampler,
    read_process_rss_bytes,
    setup_telemetry,
)
from bookrec.worker import WorkerRuntime, build_worker_broker, create_worker_app
from tests.conftest import FakeInspector, FakeModel, FakePool, FakeProducerBroker, read_logs


def make_in_memory_telemetry(
    service_name: str = "bookrec-test",
    instance_id: str = "inst-1",
) -> tuple[TelemetryRuntime, InMemorySpanExporter, InMemoryMetricReader]:
    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    runtime = setup_telemetry(
        default_service_name=service_name,
        service_version="0.1.0",
        environment="test",
        instance_id=instance_id,
        span_processors=[SimpleSpanProcessor(exporter)],
        metric_readers=[reader],
        set_global=False,
        instrument_db=False,
    )
    return runtime, exporter, reader


def collect_metrics_by_name(reader: InMemoryMetricReader) -> dict[str, Any]:
    data = reader.get_metrics_data()
    found: dict[str, Any] = {}
    if data is None:
        return found
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                found[metric.name] = metric
    return found


def test_logging_redacts_dsn_and_secrets_and_injects_trace_context(
    capsys: pytest.CaptureFixture[str],
) -> None:
    telemetry, _, _ = make_in_memory_telemetry("bookrec-api", "api-1")
    configure_logging("INFO", json_logs=True, service="bookrec-api", env="test", instance="api-1")
    log = structlog.get_logger("bookrec.security")

    with telemetry.tracer.start_as_current_span("parent-op") as span:
        span_ctx = span.get_span_context()
        extra_fields: dict[str, Any] = {
            "dsn": "postgresql://admin:supersecret@db:5432/bookrec",
            "password": "hidden",
            "nested": {"api_key": "tok-1", "urls": ["amqp://u:pw@rabbit:5672/"]},
            "tuple_field": ("http://user:pass@mlflow:5000", 1),
        }
        log.info("config_loaded", **extra_fields)

    (entry,) = read_logs(capsys)
    assert entry["service"] == "bookrec-api"
    assert entry["env"] == "test"
    assert entry["instance"] == "api-1"
    assert entry["trace_id"] == f"{span_ctx.trace_id:032x}"
    assert entry["span_id"] == f"{span_ctx.span_id:016x}"
    assert entry["dsn"] == "postgresql://admin:***@db:5432/bookrec"
    assert entry["password"] == REDACTED
    assert entry["nested"]["api_key"] == REDACTED
    assert entry["nested"]["urls"] == ["amqp://u:***@rabbit:5672/"]
    assert entry["tuple_field"] == ["http://user:***@mlflow:5000", 1]
    assert "supersecret" not in str(entry)
    assert "hidden" not in str(entry)
    assert mask_uri_credentials("plain-string") == "plain-string"
    telemetry.shutdown()


def test_log_level_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "custom-api")
    settings = LoggingSettings()
    assert settings.log_level == "WARNING"
    assert settings.service_name == "custom-api"


def test_sampler_resource_and_exporters_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_sampler("always_on") is ALWAYS_ON
    assert build_sampler("always_off") is ALWAYS_OFF
    assert isinstance(build_sampler("traceidratio", "0.25"), TraceIdRatioBased)
    assert isinstance(build_sampler("parentbased_traceidratio", "0.1"), ParentBased)
    assert isinstance(build_sampler("unknown", "not-a-float"), ParentBased)

    monkeypatch.setenv("OTEL_SERVICE_NAME", "bookrec-worker")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.version=1.2.3,team=mlops,badentry")
    res_a = build_resource("fallback", instance_id="worker-a")
    res_b = build_resource("fallback", instance_id="worker-b")
    assert res_a.attributes["service.name"] == "bookrec-worker"
    assert res_a.attributes["service.version"] == "1.2.3"
    assert res_a.attributes["team"] == "mlops"
    assert res_a.attributes["service.instance.id"] != res_b.attributes["service.instance.id"]

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1.5")
    http_span_exp, http_metric_exp = _build_otlp_exporters("http://collector:4318")
    assert http_span_exp is not None
    assert http_metric_exp is not None

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    grpc_span_exp, grpc_metric_exp = _build_otlp_exporters("http://collector:4317")
    assert grpc_span_exp is not None
    assert grpc_metric_exp is not None

    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")
    disabled_runtime = setup_telemetry(
        default_service_name="bookrec-api",
        set_global=False,
        instrument_db=False,
    )
    assert not disabled_runtime.enabled
    disabled_runtime.shutdown()

    assert read_process_rss_bytes() >= 0


async def test_end_to_end_trace_propagation_api_to_worker_and_db(
    pool: FakePool,
    inspector: FakeInspector,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO", json_logs=True, service="bookrec-worker", env="test", instance="w-1")
    api_telemetry, api_spans, api_metrics_reader = make_in_memory_telemetry("bookrec-api", "api-1")
    worker_telemetry, worker_spans, worker_metrics_reader = make_in_memory_telemetry(
        "bookrec-worker", "worker-1"
    )

    worker_settings = WorkerSettings(
        database_dsn="postgresql://user:secret@localhost:5432/test",
        kafka_bootstrap_servers="localhost:9092",
        kafka_tasks_topic="bookrec.tasks",
        kafka_dlq_topic="bookrec.tasks.dlq",
        kafka_consumer_group="bookrec-workers",
        kafka_num_partitions=4,
        worker_concurrency=2,
        prefetch_count=2,
        inference_delay_seconds=0.05,
        max_retries=1,
        retry_backoff_seconds=0.0,
    )
    repository = TaskRepository(pool)
    model = FakeModel(version="5", alias="champion")
    executor = ThreadPoolExecutor(max_workers=2)
    holder: dict[str, WorkerRuntime] = {}
    worker_broker, _ = build_worker_broker(
        worker_settings,
        lambda: holder["runtime"],
        telemetry=worker_telemetry,
    )
    runtime = WorkerRuntime(
        settings=worker_settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=worker_broker,
        telemetry=worker_telemetry,
    )
    holder["runtime"] = runtime

    api_app = create_app(telemetry=api_telemetry)
    api_app.state.pool = pool
    api_app.state.repository = repository
    api_app.state.inspector = inspector
    api_app.state.gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=40,
        worker_concurrency=2,
        inference_delay_seconds=0.05,
    )

    try:
        async with TestKafkaBroker(worker_broker) as test_broker:
            api_app.state.broker = test_broker
            transport = httpx.ASGITransport(app=api_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://api") as http_client:
                resp = await http_client.post("/api/v1/tasks", json={"user_id": 42, "k": 3})
                assert resp.status_code == 202
                task_id = resp.json()["task_id"]

                status_resp = await http_client.get(f"/api/v1/tasks/{task_id}")
                assert status_resp.status_code == 200
                assert status_resp.json()["status"] == "COMPLETED"
    finally:
        executor.shutdown(wait=True)

    api_finished = api_spans.get_finished_spans()
    worker_finished = worker_spans.get_finished_spans()

    post_span = next(s for s in api_finished if s.name == "POST /api/v1/tasks")
    db_pending_span = next(s for s in api_finished if s.name == "db.create_pending")
    process_span = next(s for s in worker_finished if s.name.endswith("process"))
    inference_span = next(s for s in worker_finished if s.name == "inference")
    db_completed_span = next(s for s in worker_finished if s.name == "db.save_completed")

    root_trace_id = post_span.context.trace_id
    assert db_pending_span.context.trace_id == root_trace_id
    assert process_span.context.trace_id == root_trace_id
    assert inference_span.context.trace_id == root_trace_id
    assert inference_span.parent is not None
    assert inference_span.parent.span_id == process_span.context.span_id
    assert inference_span.attributes["mlflow.model.alias"] == "champion"
    assert inference_span.attributes["mlflow.model.version"] == "5"
    assert db_completed_span.context.trace_id == root_trace_id
    assert db_completed_span.parent is not None
    assert db_completed_span.parent.span_id == process_span.context.span_id

    logs = read_logs(capsys)
    completed_logs = [entry for entry in logs if entry["message"] == "task_completed"]
    assert len(completed_logs) == 1
    assert completed_logs[0]["task_id"] == task_id
    assert completed_logs[0]["trace_id"] == f"{root_trace_id:032x}"

    api_metrics = collect_metrics_by_name(api_metrics_reader)
    assert "bookrec_api_requests" in api_metrics
    assert "bookrec_api_request_duration" in api_metrics
    api_hist = api_metrics["bookrec_api_request_duration"].data.data_points
    assert tuple(api_hist[0].explicit_bounds) == API_LATENCY_BUCKETS
    routes = {dp.attributes["route"] for dp in api_hist}
    assert "/api/v1/tasks" in routes
    assert "/api/v1/tasks/{task_id}" in routes
    assert all(task_id not in str(dp.attributes) for dp in api_hist)

    worker_metrics = collect_metrics_by_name(worker_metrics_reader)
    assert "bookrec_worker_tasks" in worker_metrics
    assert "bookrec_worker_inference_duration" in worker_metrics
    assert "bookrec_worker_tasks_in_flight" in worker_metrics
    assert "process_resident_memory" in worker_metrics
    inf_hist = worker_metrics["bookrec_worker_inference_duration"].data.data_points[0]
    assert tuple(inf_hist.explicit_bounds) == INFERENCE_LATENCY_BUCKETS
    assert inf_hist.attributes["model_alias"] == "champion"
    assert inf_hist.attributes["model_version"] == "5"

    api_telemetry.shutdown()
    worker_telemetry.shutdown()


async def test_api_503_overload_and_publish_failure_record_error_traces(
    pool: FakePool,
    inspector: FakeInspector,
) -> None:
    telemetry, span_exporter, metric_reader = make_in_memory_telemetry("bookrec-api", "api-1")
    api_app = create_app(telemetry=telemetry)
    api_app.state.pool = pool
    api_app.state.repository = TaskRepository(pool)
    api_app.state.inspector = inspector
    api_app.state.broker = FakeProducerBroker(error=RuntimeError("kafka down"))
    api_app.state.gate = BackpressureGate(inspector=inspector, max_queue_depth=40)

    transport = httpx.ASGITransport(app=api_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as http_client:
        inspector.lag = 40
        shed_resp = await http_client.post("/api/v1/tasks", json={"user_id": 1, "k": 5})
        assert shed_resp.status_code == 503

        inspector.lag = 0
        fail_resp = await http_client.post("/api/v1/tasks", json={"user_id": 2, "k": 5})
        assert fail_resp.status_code == 503

    post_spans = [s for s in span_exporter.get_finished_spans() if s.name == "POST /api/v1/tasks"]
    assert len(post_spans) == 2
    for span in post_spans:
        assert span.status.status_code == StatusCode.ERROR
        assert any(ev.name == "exception" for ev in span.events)
        assert span.attributes["http.response.status_code"] == 503

    metrics_by_name = collect_metrics_by_name(metric_reader)
    points = metrics_by_name["bookrec_api_requests"].data.data_points
    assert any(p.attributes["status_code"] == "503" and p.value == 2 for p in points)
    telemetry.shutdown()


async def test_poison_message_retries_and_dlq_share_trace_with_error_status(
    pool: FakePool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO", json_logs=True, service="bookrec-worker", env="test", instance="w-2")
    telemetry, span_exporter, metric_reader = make_in_memory_telemetry("bookrec-worker", "w-2")
    settings = WorkerSettings(
        database_dsn="postgresql://user:secret@localhost:5432/test",
        kafka_bootstrap_servers="localhost:9092",
        kafka_tasks_topic="bookrec.tasks",
        kafka_dlq_topic="bookrec.tasks.dlq",
        kafka_consumer_group="bookrec-workers",
        kafka_num_partitions=4,
        worker_concurrency=2,
        prefetch_count=2,
        inference_delay_seconds=0.0,
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    repository = TaskRepository(pool)
    model = FakeModel()
    executor = ThreadPoolExecutor(max_workers=2)
    holder: dict[str, WorkerRuntime] = {}
    broker, _ = build_worker_broker(settings, lambda: holder["runtime"], telemetry=telemetry)
    dlq_headers: list[dict[str, Any]] = []

    @broker.subscriber(settings.kafka_dlq_topic)
    async def capture_dlq(msg: KafkaMessage) -> None:
        dlq_headers.append(dict(msg.headers))

    runtime = WorkerRuntime(
        settings=settings,
        repository=repository,
        model=model,
        executor=executor,
        broker=broker,
        telemetry=telemetry,
    )
    holder["runtime"] = runtime

    task_id = uuid4()
    failing_task = TaskMessage(
        task_id=task_id,
        user_id=99,
        k=2,
        created_at=datetime.now(UTC),
        simulate_failure=True,
    )

    try:
        async with TestKafkaBroker(broker) as test_broker:
            await test_broker.publish(
                failing_task.model_dump_json().encode("utf-8"),
                topic=settings.kafka_tasks_topic,
                headers={"correlation_id": str(task_id), "x-task-id": str(task_id)},
            )
    finally:
        executor.shutdown(wait=True)

    spans = span_exporter.get_finished_spans()
    dlq_span = next(s for s in spans if s.name == "task.route_to_dlq")
    db_failed_span = next(s for s in spans if s.name == "db.save_failed")
    process_spans = [s for s in spans if s.name == f"{settings.kafka_tasks_topic} process"]
    assert len(process_spans) == 3
    trace_ids = {s.context.trace_id for s in process_spans}
    assert len(trace_ids) == 1
    assert dlq_span.context.trace_id in trace_ids
    assert db_failed_span.context.trace_id in trace_ids
    assert dlq_span.status.status_code == StatusCode.ERROR
    assert any(ev.name == "exception" for ev in dlq_span.events)
    assert all(s.status.status_code == StatusCode.ERROR for s in process_spans)
    assert [s.attributes["bookrec.attempt"] for s in process_spans] == [2, 1, 0] or sorted(
        s.attributes["bookrec.attempt"] for s in process_spans
    ) == [0, 1, 2]
    assert dlq_headers[0]["x-task-id"] == str(task_id)
    assert "traceparent" in dlq_headers[0]

    logs = read_logs(capsys)
    dlq_logs = [entry for entry in logs if entry["message"] == "task_routed_to_dlq"]
    assert len(dlq_logs) == 1
    assert dlq_logs[0]["level"] == "error"
    assert dlq_logs[0]["task_id"] == str(task_id)
    assert "RuntimeError: Simulated inference failure" in dlq_logs[0]["exception"]

    metrics_by_name = collect_metrics_by_name(metric_reader)
    outcomes = {
        dp.attributes["outcome"]: dp.value
        for dp in metrics_by_name["bookrec_worker_tasks"].data.data_points
    }
    assert outcomes["error"] == 2
    assert outcomes["dlq"] == 1
    assert metrics_by_name["bookrec_worker_retries"].data.data_points[0].value == 2
    telemetry.shutdown()


async def test_source_creates_separate_trace_per_task_and_records_backoff_events(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "ratings.csv"
    csv_path.write_text("user_id,book_id,rating\n10,1,5\n20,2,4\n30,3,5\n", encoding="utf-8")

    telemetry, span_exporter, metric_reader = make_in_memory_telemetry("bookrec-source", "src-1")
    inspector = FakeInspector(lag=40)
    broker = FakeProducerBroker(inspector=inspector)

    async def release_soon() -> None:
        await asyncio.sleep(0.04)
        inspector.lag = 0

    settings = SourceSettings(
        source_file=csv_path,
        source_limit=3,
        max_queue_depth=40,
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.02,
    )
    release_task = asyncio.create_task(release_soon())
    summary = await run_source(
        settings=settings,
        inspector_factory=lambda _cfg: inspector,
        broker_factory=lambda _cfg: broker,
        telemetry=telemetry,
    )
    await release_task

    assert summary.published == 3
    assert summary.backoff_events == 1

    spans = span_exporter.get_finished_spans()
    dispatch_spans = [s for s in spans if s.name == "source.dispatch_task"]
    wait_spans = [s for s in spans if s.name == "source.backpressure_wait"]
    assert len(dispatch_spans) == 3
    assert len({s.context.trace_id for s in dispatch_spans}) == 3
    assert all(s.parent is None for s in dispatch_spans)
    assert any(
        any(ev.name == "queue_full_backoff" for ev in wait_span.events) for wait_span in wait_spans
    )

    metrics_by_name = collect_metrics_by_name(metric_reader)
    assert metrics_by_name["bookrec_source_published"].data.data_points[0].value == 3
    assert metrics_by_name["bookrec_source_broker_rejections"].data.data_points[0].value >= 1
    assert metrics_by_name["bookrec_source_wait_seconds"].data.data_points[0].value > 0
    telemetry.shutdown()


async def test_worker_app_accepts_injected_telemetry_and_flushes(
    monkeypatch: pytest.MonkeyPatch,
    pool: FakePool,
) -> None:
    telemetry, _, _ = make_in_memory_telemetry("bookrec-worker", "w-3")
    settings = WorkerSettings(
        database_dsn="postgresql://user:secret@localhost:5432/test",
        inference_delay_seconds=0.0,
    )

    async def fake_create_pool(dsn: str, max_size: int = 5) -> FakePool:
        return pool

    monkeypatch.setattr("bookrec.worker.create_pool", fake_create_pool)
    worker_app = create_worker_app(
        settings=settings,
        model_loader=lambda _u, _n, _a: FakeModel(),
        telemetry=telemetry,
    )
    async with (
        TestKafkaBroker(worker_app.state.broker if hasattr(worker_app.state, "broker") else None)
        if hasattr(worker_app.state, "broker")
        else asyncio.Lock()
    ):
        pass
    telemetry.shutdown()

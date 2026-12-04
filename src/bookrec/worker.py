import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI
from faststream import AckPolicy
from faststream.kafka import KafkaBroker, KafkaMessage
from faststream.kafka.schemas import Topic
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from bookrec.config import WorkerSettings
from bookrec.db import create_pool
from bookrec.inference import InferenceModel, load_mlflow_model
from bookrec.logging import configure_logging
from bookrec.repository import TaskRepository
from bookrec.schemas import TaskMessage
from bookrec.telemetry import (
    TelemetryRuntime,
    run_in_executor_with_context,
    setup_telemetry,
)

log = structlog.get_logger(__name__)

ATTEMPT_HEADER = "x-attempt"
TASK_ID_HEADER = "x-task-id"


def parse_attempt(headers: Mapping[str, Any]) -> int:
    raw = headers.get(ATTEMPT_HEADER)
    if raw is None:
        return 0
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        value = int(str(raw))
    except ValueError:
        return 0
    return max(0, value)


def extract_task_id_header(msg: KafkaMessage) -> str | None:
    raw = msg.correlation_id or msg.headers.get(TASK_ID_HEADER) or msg.headers.get("correlation_id")
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    value = str(raw).strip()
    return value or None


class WorkerRuntime:
    def __init__(
        self,
        settings: WorkerSettings,
        repository: TaskRepository,
        model: InferenceModel,
        executor: ThreadPoolExecutor,
        broker: KafkaBroker,
        telemetry: TelemetryRuntime | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.model = model
        self.executor = executor
        self.broker = broker
        self.telemetry = telemetry
        self.draining = False
        self.in_flight = 0
        self.processed_total = 0
        self.dlq_total = 0
        self.retried_total = 0
        self._idle_event = asyncio.Event()
        self._idle_event.set()

    @asynccontextmanager
    async def track_in_flight(self) -> AsyncIterator[None]:
        self.in_flight += 1
        self._idle_event.clear()
        if self.telemetry is not None:
            self.telemetry.metrics.worker_tasks_in_flight.add(1)
        try:
            yield
        finally:
            self.in_flight -= 1
            if self.telemetry is not None:
                self.telemetry.metrics.worker_tasks_in_flight.add(-1)
            if self.in_flight == 0:
                self._idle_event.set()

    async def drain(self, subscriber: Any, timeout_seconds: float) -> None:
        self.draining = True
        if subscriber is not None and hasattr(subscriber, "running"):
            subscriber.running = False
        log.info("worker_draining", in_flight=self.in_flight)
        await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_seconds)
        log.info("worker_drained")


def _run_inference_with_span(
    runtime: WorkerRuntime,
    tracer: trace.Tracer,
    task_id_str: str,
    user_id: int,
    k: int,
    attempt: int,
) -> tuple[list[dict[str, Any]], float]:
    with tracer.start_as_current_span(
        "inference",
        attributes={
            "mlflow.model.name": runtime.model.name,
            "mlflow.model.alias": runtime.model.alias,
            "mlflow.model.version": runtime.model.version,
            "bookrec.task_id": task_id_str,
            "bookrec.user_id": user_id,
            "bookrec.k": k,
            "bookrec.attempt": attempt,
        },
    ):
        started = time.perf_counter()
        recommendations = runtime.model.predict_sync(
            user_id,
            k,
            runtime.settings.inference_delay_seconds,
        )
        elapsed_seconds = time.perf_counter() - started
        if runtime.telemetry is not None:
            runtime.telemetry.metrics.worker_inference_duration.record(
                elapsed_seconds,
                {
                    "model_alias": runtime.model.alias,
                    "model_version": runtime.model.version,
                },
            )
        return recommendations, elapsed_seconds


async def execute_message(runtime: WorkerRuntime, msg: KafkaMessage) -> None:
    attempt = parse_attempt(msg.headers)
    header_task_id = extract_task_id_header(msg)
    if header_task_id is not None:
        structlog.contextvars.bind_contextvars(task_id=header_task_id)

    tracer = (
        runtime.telemetry.tracer
        if runtime.telemetry is not None
        else trace.get_tracer("bookrec", "0.1.0")
    )
    current_span = trace.get_current_span()
    current_span.set_attribute("bookrec.attempt", attempt)
    current_span.set_attribute("bookrec.max_retries", runtime.settings.max_retries)
    if header_task_id is not None:
        current_span.set_attribute("bookrec.task_id", header_task_id)

    parsed_task: TaskMessage | None = None
    try:
        parsed_task = TaskMessage.model_validate_json(msg.body)
        task_id_str = str(parsed_task.task_id)
        structlog.contextvars.bind_contextvars(task_id=task_id_str)
        current_span.set_attribute("bookrec.task_id", task_id_str)
        current_span.set_attribute("bookrec.user_id", parsed_task.user_id)
        current_span.set_attribute("bookrec.k", parsed_task.k)

        if parsed_task.simulate_failure:
            raise RuntimeError("Simulated inference failure")
        if await runtime.repository.is_terminal(parsed_task.task_id):
            log.info("task_duplicate_skipped", attempt=attempt)
            await msg.ack()
            return

        loop = asyncio.get_running_loop()
        recommendations, elapsed_seconds = await run_in_executor_with_context(
            loop,
            runtime.executor,
            _run_inference_with_span,
            runtime,
            tracer,
            task_id_str,
            parsed_task.user_id,
            parsed_task.k,
            attempt,
        )
        elapsed_ms = round(elapsed_seconds * 1000, 2)

        with tracer.start_as_current_span(
            "db.save_completed",
            attributes={
                "db.system": "postgresql",
                "db.operation": "UPSERT",
                "bookrec.task_id": task_id_str,
                "bookrec.status": "COMPLETED",
                "mlflow.model.version": runtime.model.version,
            },
        ) as db_span:
            saved = await runtime.repository.save_completed(
                task_id=parsed_task.task_id,
                user_id=parsed_task.user_id,
                k=parsed_task.k,
                created_at=parsed_task.created_at,
                model_version=runtime.model.version,
                recommendations=recommendations,
                processing_time_ms=elapsed_ms,
            )
            db_span.set_attribute("bookrec.persisted", saved)

        await msg.ack()
        runtime.processed_total += 1
        if runtime.telemetry is not None:
            runtime.telemetry.metrics.worker_tasks.add(1, {"outcome": "ok"})
        log.info(
            "task_completed",
            user_id=parsed_task.user_id,
            model_alias=runtime.model.alias,
            model_version=runtime.model.version,
            processing_time_ms=elapsed_ms,
            persisted=saved,
            attempt=attempt,
        )
    except Exception as exc:
        error_type = type(exc).__name__
        error_text = f"{error_type}: {exc}"
        resolved_task_id = str(parsed_task.task_id) if parsed_task is not None else header_task_id
        key_bytes = resolved_task_id.encode("utf-8") if resolved_task_id is not None else None
        correlation_headers = (
            {"correlation_id": resolved_task_id, TASK_ID_HEADER: resolved_task_id}
            if resolved_task_id is not None
            else {}
        )

        current_span.record_exception(exc)
        current_span.set_status(Status(StatusCode.ERROR, error_text))
        current_span.set_attribute("bookrec.error_type", error_type)
        current_span.set_attribute("bookrec.attempt", attempt)

        if attempt < runtime.settings.max_retries:
            next_attempt = attempt + 1
            backoff = runtime.settings.retry_backoff_seconds * (2**attempt)
            if backoff > 0:
                await asyncio.sleep(backoff)
            await runtime.broker.publish(
                msg.body,
                topic=runtime.settings.kafka_tasks_topic,
                key=key_bytes,
                headers={
                    ATTEMPT_HEADER: str(next_attempt),
                    "x-last-error": error_type,
                    **correlation_headers,
                },
            )
            await msg.ack()
            runtime.retried_total += 1
            if runtime.telemetry is not None:
                runtime.telemetry.metrics.worker_tasks.add(1, {"outcome": "error"})
                runtime.telemetry.metrics.worker_retries.add(1)
            log.warning(
                "task_requeued",
                attempt=next_attempt,
                max_retries=runtime.settings.max_retries,
                error=error_type,
                exc_info=True,
            )
            return

        dlq_headers = {
            "x-attempts": str(attempt + 1),
            "x-error-type": error_type,
            "x-error-message": str(exc)[:500],
            "x-original-topic": runtime.settings.kafka_tasks_topic,
            "x-failed-at": datetime.now(UTC).isoformat(),
            **correlation_headers,
        }
        with tracer.start_as_current_span(
            "task.route_to_dlq",
            attributes={
                "bookrec.dlq_topic": runtime.settings.kafka_dlq_topic,
                "bookrec.attempts": attempt + 1,
                "bookrec.error_type": error_type,
                **({"bookrec.task_id": resolved_task_id} if resolved_task_id else {}),
            },
        ) as dlq_span:
            dlq_span.record_exception(exc)
            dlq_span.set_status(Status(StatusCode.ERROR, error_text))
            await runtime.broker.publish(
                msg.body,
                topic=runtime.settings.kafka_dlq_topic,
                key=key_bytes,
                headers=dlq_headers,
            )

        if parsed_task is not None:
            with tracer.start_as_current_span(
                "db.save_failed",
                attributes={
                    "db.system": "postgresql",
                    "db.operation": "UPSERT",
                    "bookrec.task_id": str(parsed_task.task_id),
                    "bookrec.status": "FAILED",
                },
            ):
                await runtime.repository.save_failed(
                    task_id=parsed_task.task_id,
                    user_id=parsed_task.user_id,
                    k=parsed_task.k,
                    created_at=parsed_task.created_at,
                    error=error_text[:500],
                )
        await msg.ack()
        runtime.dlq_total += 1
        if runtime.telemetry is not None:
            runtime.telemetry.metrics.worker_tasks.add(1, {"outcome": "dlq"})
        log.error(
            "task_routed_to_dlq",
            attempt=attempt,
            attempts=attempt + 1,
            error=error_type,
            dlq_topic=runtime.settings.kafka_dlq_topic,
            exc_info=True,
        )


def build_worker_broker(
    settings: WorkerSettings,
    runtime_getter: Callable[[], WorkerRuntime],
    telemetry: TelemetryRuntime | None = None,
) -> tuple[KafkaBroker, Any]:
    middlewares = [telemetry.kafka_middleware()] if telemetry is not None else []
    broker = KafkaBroker(
        settings.kafka_bootstrap_servers,
        acks="all",
        enable_idempotence=True,
        graceful_timeout=settings.shutdown_timeout_seconds,
        ack_policy=AckPolicy.MANUAL,
        middlewares=middlewares,
        logger=logging.getLogger("bookrec.faststream"),
    )
    subscriber_consumers = min(settings.worker_concurrency, settings.prefetch_count)
    per_consumer_poll = max(1, math.ceil(settings.prefetch_count / subscriber_consumers))
    tasks_topic = Topic(
        settings.kafka_tasks_topic,
        num_partitions=settings.kafka_num_partitions,
        replication_factor=1,
        declare=True,
    )
    subscriber = broker.subscriber(
        tasks_topic,
        group_id=settings.kafka_consumer_group,
        auto_offset_reset="earliest",
        max_workers=subscriber_consumers,
        max_poll_records=per_consumer_poll,
        ack_policy=AckPolicy.MANUAL,
    )

    @subscriber
    async def handle_task(msg: KafkaMessage) -> None:
        runtime = runtime_getter()
        if runtime.draining:
            return
        structlog.contextvars.clear_contextvars()
        header_task_id = extract_task_id_header(msg)
        if header_task_id is not None:
            structlog.contextvars.bind_contextvars(task_id=header_task_id)
        try:
            async with runtime.track_in_flight():
                await asyncio.shield(execute_message(runtime, msg))
        finally:
            structlog.contextvars.clear_contextvars()

    return broker, subscriber


def create_worker_app(
    settings: WorkerSettings | None = None,
    model_loader: Callable[[str, str, str], InferenceModel] = load_mlflow_model,
    telemetry: TelemetryRuntime | None = None,
) -> FastAPI:
    resolved_settings = settings or WorkerSettings()
    owns_telemetry = telemetry is None
    resolved_telemetry = telemetry or setup_telemetry(
        default_service_name=resolved_settings.service_name,
        service_version=resolved_settings.service_version,
        environment=resolved_settings.environment,
        instance_id=resolved_settings.instance_id,
    )
    holder: dict[str, WorkerRuntime] = {}
    broker, subscriber = build_worker_broker(
        resolved_settings,
        lambda: holder["runtime"],
        telemetry=resolved_telemetry,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info(
            "worker_starting",
            model_name=resolved_settings.mlflow_model_name,
            model_alias=resolved_settings.mlflow_model_alias,
            worker_concurrency=resolved_settings.worker_concurrency,
            prefetch_count=resolved_settings.prefetch_count,
            inference_delay_seconds=resolved_settings.inference_delay_seconds,
        )
        pool = await create_pool(
            resolved_settings.database_dsn,
            max_size=max(5, resolved_settings.worker_concurrency + 2),
        )
        repository = TaskRepository(pool)
        await repository.ensure_schema()
        executor = ThreadPoolExecutor(
            max_workers=resolved_settings.worker_concurrency,
            thread_name_prefix="bookrec-infer",
        )
        try:
            loop = asyncio.get_running_loop()
            model = await loop.run_in_executor(
                executor,
                model_loader,
                resolved_settings.mlflow_tracking_uri,
                resolved_settings.mlflow_model_name,
                resolved_settings.mlflow_model_alias,
            )
            log.info(
                "worker_model_loaded",
                model_name=model.name,
                model_alias=model.alias,
                model_version=model.version,
            )
            runtime = WorkerRuntime(
                settings=resolved_settings,
                repository=repository,
                model=model,
                executor=executor,
                broker=broker,
                telemetry=resolved_telemetry,
            )
            holder["runtime"] = runtime
            app.state.runtime = runtime
            app.state.broker = broker
            app.state.telemetry = resolved_telemetry
            await broker.start()
            log.info("worker_started")
            try:
                yield
            finally:
                log.info("worker_stopping")
                await runtime.drain(
                    subscriber=subscriber,
                    timeout_seconds=resolved_settings.shutdown_timeout_seconds,
                )
                await broker.stop()
                log.info("worker_broker_stopped")
        finally:
            executor.shutdown(wait=True)
            await pool.close()
            if owns_telemetry:
                resolved_telemetry.shutdown()
            else:
                resolved_telemetry.force_flush()
            log.info("worker_stopped")

    app = FastAPI(title="BookRec Worker", openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        runtime = holder.get("runtime")
        if runtime is None:
            return {"status": "starting"}
        return {
            "status": "draining" if runtime.draining else "ok",
            "model_version": runtime.model.version,
            "in_flight": runtime.in_flight,
            "processed_total": runtime.processed_total,
            "retried_total": runtime.retried_total,
            "dlq_total": runtime.dlq_total,
        }

    return app


def main() -> None:
    settings = WorkerSettings()
    configure_logging(
        settings.log_level,
        settings.log_json,
        service=settings.service_name,
        env=settings.environment,
        instance=settings.instance_id,
    )
    uvicorn.run(
        create_worker_app(settings),
        host=settings.worker_host,
        port=settings.worker_port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=int(math.ceil(settings.shutdown_timeout_seconds)),
    )


if __name__ == "__main__":
    main()

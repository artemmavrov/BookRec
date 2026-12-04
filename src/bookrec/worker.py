import asyncio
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

from bookrec.config import LoggingSettings, WorkerSettings
from bookrec.db import create_pool
from bookrec.inference import InferenceModel, load_mlflow_model
from bookrec.logging import configure_logging
from bookrec.repository import TaskRepository
from bookrec.schemas import TaskMessage

log = structlog.get_logger(__name__)

ATTEMPT_HEADER = "x-attempt"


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


class WorkerRuntime:
    def __init__(
        self,
        settings: WorkerSettings,
        repository: TaskRepository,
        model: InferenceModel,
        executor: ThreadPoolExecutor,
        broker: KafkaBroker,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.model = model
        self.executor = executor
        self.broker = broker
        self.draining = False
        self.in_flight = 0
        self.processed_total = 0
        self.dlq_total = 0
        self.retried_total = 0
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._prefetch_guard = asyncio.Semaphore(settings.prefetch_count)

    @asynccontextmanager
    async def track_in_flight(self) -> AsyncIterator[None]:
        async with self._prefetch_guard:
            self.in_flight += 1
            self._idle_event.clear()
            try:
                yield
            finally:
                self.in_flight -= 1
                if self.in_flight == 0:
                    self._idle_event.set()

    async def drain(self, subscriber: Any, timeout_seconds: float) -> None:
        self.draining = True
        if subscriber is not None and hasattr(subscriber, "running"):
            subscriber.running = False
        log.info("worker_draining", in_flight=self.in_flight)
        await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_seconds)
        log.info("worker_drained")


async def execute_message(runtime: WorkerRuntime, msg: KafkaMessage) -> None:
    attempt = parse_attempt(msg.headers)
    parsed_task: TaskMessage | None = None
    try:
        parsed_task = TaskMessage.model_validate_json(msg.body)
        if parsed_task.simulate_failure:
            raise RuntimeError("Simulated inference failure")
        if await runtime.repository.is_terminal(parsed_task.task_id):
            log.info(
                "task_duplicate_skipped",
                task_id=str(parsed_task.task_id),
                attempt=attempt,
            )
            await msg.ack()
            return

        loop = asyncio.get_running_loop()
        started = time.perf_counter()
        recommendations = await loop.run_in_executor(
            runtime.executor,
            runtime.model.predict_sync,
            parsed_task.user_id,
            parsed_task.k,
            runtime.settings.inference_delay_seconds,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        saved = await runtime.repository.save_completed(
            task_id=parsed_task.task_id,
            user_id=parsed_task.user_id,
            k=parsed_task.k,
            created_at=parsed_task.created_at,
            model_version=runtime.model.version,
            recommendations=recommendations,
            processing_time_ms=elapsed_ms,
        )
        await msg.ack()
        runtime.processed_total += 1
        log.info(
            "task_completed",
            task_id=str(parsed_task.task_id),
            user_id=parsed_task.user_id,
            model_version=runtime.model.version,
            processing_time_ms=elapsed_ms,
            persisted=saved,
        )
    except Exception as exc:
        error_type = type(exc).__name__
        error_text = f"{error_type}: {exc}"
        key_bytes = str(parsed_task.task_id).encode("utf-8") if parsed_task is not None else None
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
                },
            )
            await msg.ack()
            runtime.retried_total += 1
            log.warning(
                "task_requeued",
                task_id=str(parsed_task.task_id) if parsed_task else None,
                attempt=next_attempt,
                max_retries=runtime.settings.max_retries,
                error=error_type,
            )
            return

        dlq_headers = {
            "x-attempts": str(attempt + 1),
            "x-error-type": error_type,
            "x-error-message": str(exc)[:500],
            "x-original-topic": runtime.settings.kafka_tasks_topic,
            "x-failed-at": datetime.now(UTC).isoformat(),
        }
        await runtime.broker.publish(
            msg.body,
            topic=runtime.settings.kafka_dlq_topic,
            key=key_bytes,
            headers=dlq_headers,
        )
        if parsed_task is not None:
            await runtime.repository.save_failed(
                task_id=parsed_task.task_id,
                user_id=parsed_task.user_id,
                k=parsed_task.k,
                created_at=parsed_task.created_at,
                error=error_text[:500],
            )
        await msg.ack()
        runtime.dlq_total += 1
        log.error(
            "task_routed_to_dlq",
            task_id=str(parsed_task.task_id) if parsed_task else None,
            attempts=attempt + 1,
            error=error_type,
        )


def build_worker_broker(
    settings: WorkerSettings,
    runtime_getter: Callable[[], WorkerRuntime],
) -> tuple[KafkaBroker, Any]:
    broker = KafkaBroker(
        settings.kafka_bootstrap_servers,
        acks="all",
        enable_idempotence=True,
        graceful_timeout=settings.shutdown_timeout_seconds,
        ack_policy=AckPolicy.MANUAL,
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
        async with runtime.track_in_flight():
            await asyncio.shield(execute_message(runtime, msg))

    return broker, subscriber


def create_worker_app(
    settings: WorkerSettings | None = None,
    model_loader: Callable[[str, str, str], InferenceModel] = load_mlflow_model,
) -> FastAPI:
    resolved_settings = settings or WorkerSettings()
    holder: dict[str, WorkerRuntime] = {}
    broker, subscriber = build_worker_broker(resolved_settings, lambda: holder["runtime"])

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
            )
            holder["runtime"] = runtime
            app.state.runtime = runtime
            app.state.broker = broker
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
    logging_settings = LoggingSettings()
    configure_logging(logging_settings.log_level, logging_settings.log_json)
    settings = WorkerSettings()
    uvicorn.run(
        create_worker_app(settings),
        host=settings.worker_host,
        port=settings.worker_port,
        timeout_graceful_shutdown=int(math.ceil(settings.shutdown_timeout_seconds)),
    )


if __name__ == "__main__":
    main()

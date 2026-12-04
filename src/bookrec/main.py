import logging
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from faststream.kafka import KafkaBroker
from starlette.middleware.base import BaseHTTPMiddleware

from bookrec.api import healthz
from bookrec.api.v1 import health, tasks, version
from bookrec.backpressure import BackpressureGate, KafkaQueueInspector, QueueInspector
from bookrec.config import LoggingSettings, Settings, get_settings
from bookrec.db import create_pool
from bookrec.logging import configure_logging
from bookrec.middleware import request_logging
from bookrec.repository import TaskRepository
from bookrec.telemetry import TelemetryRuntime, setup_telemetry

logging_settings = LoggingSettings()
configure_logging(
    logging_settings.log_level,
    logging_settings.log_json,
    service=logging_settings.service_name,
    env=logging_settings.environment,
    instance=logging_settings.instance_id,
)

log = structlog.get_logger(__name__)


def create_inspector(settings: Settings) -> QueueInspector:
    return KafkaQueueInspector(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        tasks_topic=settings.kafka_tasks_topic,
        dlq_topic=settings.kafka_dlq_topic,
        consumer_group=settings.kafka_consumer_group,
        num_partitions=settings.kafka_num_partitions,
    )


def create_producer_broker(
    settings: Settings,
    telemetry: TelemetryRuntime | None = None,
) -> KafkaBroker:
    middlewares = [telemetry.kafka_middleware()] if telemetry is not None else []
    return KafkaBroker(
        settings.kafka_bootstrap_servers,
        acks="all",
        enable_idempotence=True,
        middlewares=middlewares,
        logger=logging.getLogger("bookrec.faststream"),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    telemetry: TelemetryRuntime | None = getattr(app.state, "telemetry", None)
    log.info("app_starting", version=version.APP_VERSION, log_level=settings.log_level)
    pool = await create_pool(settings.database_dsn)
    log.info("db_pool_created")
    repository = TaskRepository(pool)
    await repository.ensure_schema()
    inspector = create_inspector(settings)
    await inspector.start()
    broker = create_producer_broker(settings, telemetry=telemetry)
    await broker.start()
    log.info("kafka_connected")
    app.state.pool = pool
    app.state.repository = repository
    app.state.inspector = inspector
    app.state.broker = broker
    app.state.gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=settings.max_queue_depth,
        worker_concurrency=settings.worker_concurrency,
        inference_delay_seconds=settings.inference_delay_seconds,
    )
    try:
        yield
    finally:
        log.info("app_stopping")
        await broker.stop()
        await inspector.close()
        log.info("kafka_closed")
        await pool.close()
        log.info("db_pool_closed")
        if telemetry is not None:
            telemetry.force_flush()


def create_app(telemetry: TelemetryRuntime | None = None) -> FastAPI:
    resolved_telemetry = telemetry or setup_telemetry(
        default_service_name=logging_settings.service_name,
        service_version=logging_settings.service_version,
        environment=logging_settings.environment,
        instance_id=logging_settings.instance_id,
    )
    application = FastAPI(title="BookRec", lifespan=lifespan)
    application.state.telemetry = resolved_telemetry
    application.add_middleware(BaseHTTPMiddleware, dispatch=request_logging)
    application.include_router(healthz.router)
    application.include_router(version.router)
    application.include_router(health.router)
    application.include_router(tasks.router)
    resolved_telemetry.instrument_fastapi(application)
    return application


app = create_app()

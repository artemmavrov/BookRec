import argparse
import asyncio
import csv
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import structlog
from faststream.kafka import KafkaBroker

from bookrec.backpressure import BackpressureGate, KafkaQueueInspector, QueueInspector
from bookrec.config import LoggingSettings, SourceSettings
from bookrec.logging import configure_logging
from bookrec.schemas import TaskMessage

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class SourceSummary:
    published: int
    elapsed_seconds: float
    avg_rate_tasks_per_sec: float
    backoff_events: int
    total_backoff_seconds: float


def iter_user_ids(path: Path, limit: int) -> Iterator[int]:
    emitted = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "user_id" not in reader.fieldnames:
            raise ValueError(f"CSV file {path} must contain a user_id column")
        for row in reader:
            if emitted >= limit:
                break
            yield int(row["user_id"])
            emitted += 1


def create_source_inspector(settings: SourceSettings) -> QueueInspector:
    return KafkaQueueInspector(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        tasks_topic=settings.kafka_tasks_topic,
        dlq_topic=settings.kafka_dlq_topic,
        consumer_group=settings.kafka_consumer_group,
        num_partitions=settings.kafka_num_partitions,
    )


def create_source_broker(settings: SourceSettings) -> KafkaBroker:
    return KafkaBroker(
        settings.kafka_bootstrap_servers,
        acks="all",
        enable_idempotence=True,
    )


async def run_source(
    settings: SourceSettings,
    inspector_factory: Callable[[SourceSettings], QueueInspector] = create_source_inspector,
    broker_factory: Callable[[SourceSettings], KafkaBroker] = create_source_broker,
    on_publish: Callable[[int, float, int, float], None] | None = None,
) -> SourceSummary:
    inspector = inspector_factory(settings)
    broker = broker_factory(settings)
    gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=settings.max_queue_depth,
        worker_concurrency=settings.worker_concurrency,
        inference_delay_seconds=settings.inference_delay_seconds,
        backoff_base_seconds=settings.backoff_base_seconds,
        backoff_max_seconds=settings.backoff_max_seconds,
    )
    await inspector.start()
    try:
        await broker.start()
        try:
            started = time.perf_counter()
            window_started = started
            window_count = 0
            published = 0
            backoff_events = 0
            total_backoff = 0.0

            log.info(
                "source_started",
                file=str(settings.source_file),
                limit=settings.source_limit,
                max_queue_depth=settings.max_queue_depth,
            )

            for user_id in iter_user_ids(settings.source_file, settings.source_limit):
                async with gate.wait_and_reserve() as reservation:
                    if reservation.attempts > 0:
                        backoff_events += 1
                        total_backoff += reservation.waited_seconds
                    task_id = uuid4()
                    message = TaskMessage(
                        task_id=task_id,
                        user_id=user_id,
                        k=settings.source_default_k,
                        created_at=datetime.now(UTC),
                    )
                    await broker.publish(
                        message.model_dump_json().encode("utf-8"),
                        topic=settings.kafka_tasks_topic,
                        key=str(task_id).encode("utf-8"),
                    )

                published += 1
                window_count += 1
                now = time.perf_counter()
                if on_publish is not None:
                    on_publish(
                        published,
                        now - started,
                        reservation.queue_depth,
                        reservation.waited_seconds,
                    )
                if now - window_started >= 1.0 or published == settings.source_limit:
                    window_elapsed = max(now - window_started, 1e-6)
                    log.info(
                        "source_progress",
                        published=published,
                        limit=settings.source_limit,
                        rate_tasks_per_sec=round(window_count / window_elapsed, 2),
                        queue_depth=reservation.queue_depth,
                        backoff_events=backoff_events,
                    )
                    window_started = now
                    window_count = 0

            elapsed = max(time.perf_counter() - started, 1e-6)
            summary = SourceSummary(
                published=published,
                elapsed_seconds=round(elapsed, 3),
                avg_rate_tasks_per_sec=round(published / elapsed, 2),
                backoff_events=backoff_events,
                total_backoff_seconds=round(total_backoff, 3),
            )
            log.info(
                "source_finished",
                published=summary.published,
                elapsed_seconds=summary.elapsed_seconds,
                avg_rate_tasks_per_sec=summary.avg_rate_tasks_per_sec,
                backoff_events=summary.backoff_events,
                total_backoff_seconds=summary.total_backoff_seconds,
            )
            return summary
        finally:
            await broker.stop()
    finally:
        await inspector.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bookrec-source")
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--max-queue-depth", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging_settings = LoggingSettings()
    configure_logging(logging_settings.log_level, logging_settings.log_json)
    args = build_parser().parse_args(argv)
    overrides = {}
    if args.file is not None:
        overrides["source_file"] = args.file
    if args.limit is not None:
        overrides["source_limit"] = args.limit
    if args.k is not None:
        overrides["source_default_k"] = args.k
    if args.max_queue_depth is not None:
        overrides["max_queue_depth"] = args.max_queue_depth
    settings = SourceSettings(**overrides)
    asyncio.run(run_source(settings))


if __name__ == "__main__":
    main()

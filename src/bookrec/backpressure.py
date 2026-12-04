import asyncio
import math
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from aiokafka import AIOKafkaConsumer, TopicPartition
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import (
    CoordinatorLoadInProgressError,
    GroupCoordinatorNotAvailableError,
    TopicAlreadyExistsError,
)

ACTIVE_GROUP_STATES = frozenset({"Stable", "PreparingRebalance", "CompletingRebalance"})
MIN_EFFECTIVE_INFERENCE_SECONDS = 0.05


@dataclass(frozen=True)
class QueueSnapshot:
    lag: int
    end_offset: int
    committed_offset: int
    active_consumers: int


@dataclass(frozen=True)
class ReservationStats:
    queue_depth: int
    waited_seconds: float
    attempts: int


class OverloadError(Exception):
    def __init__(self, retry_after: int, queue_depth: int, max_queue_depth: int) -> None:
        super().__init__(f"Queue overloaded: {queue_depth}/{max_queue_depth}")
        self.retry_after = retry_after
        self.queue_depth = queue_depth
        self.max_queue_depth = max_queue_depth


class QueueInspector(Protocol):
    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def snapshot(self) -> QueueSnapshot: ...

    async def broker_version(self) -> str: ...


def compute_retry_after(
    snapshot: QueueSnapshot,
    in_flight: int,
    max_queue_depth: int,
    worker_concurrency: int,
    inference_delay_seconds: float,
) -> int:
    total_depth = snapshot.lag + in_flight
    service_time = max(inference_delay_seconds, MIN_EFFECTIVE_INFERENCE_SECONDS)
    if snapshot.active_consumers > 0:
        excess = max(total_depth - max_queue_depth + 1, 1)
        drain_seconds = (excess * service_time) / snapshot.active_consumers
    else:
        backlog = max(total_depth + 1, 1)
        drain_seconds = (backlog * service_time) / max(worker_concurrency, 1)
    return max(1, math.ceil(drain_seconds))


def compute_backoff_delay(attempt: int, base_seconds: float, max_seconds: float) -> float:
    jitter = 0.8 + 0.4 * (int.from_bytes(os.urandom(2), "big") / 65535)
    raw = min(max_seconds, base_seconds * (2 ** min(attempt, 8)))
    return raw * jitter


class KafkaQueueInspector:
    def __init__(
        self,
        bootstrap_servers: str,
        tasks_topic: str,
        dlq_topic: str,
        consumer_group: str,
        num_partitions: int,
    ) -> None:
        self._bootstrap_servers = bootstrap_servers
        self._tasks_topic = tasks_topic
        self._dlq_topic = dlq_topic
        self._consumer_group = consumer_group
        self._num_partitions = num_partitions
        self._admin: AIOKafkaAdminClient | None = None
        self._probe_consumer: AIOKafkaConsumer | None = None

    async def start(self) -> None:
        self._admin = AIOKafkaAdminClient(bootstrap_servers=self._bootstrap_servers)
        await self._admin.start()
        try:
            await self.ensure_topics()
            await self._warm_coordinator()
            self._probe_consumer = AIOKafkaConsumer(bootstrap_servers=self._bootstrap_servers)
            await self._probe_consumer.start()
        except Exception:
            await self.close()
            raise

    async def _warm_coordinator(self) -> None:
        if self._admin is None:
            return
        for _ in range(15):
            try:
                await self._admin.find_coordinator(self._consumer_group)
                return
            except (GroupCoordinatorNotAvailableError, CoordinatorLoadInProgressError):
                await asyncio.sleep(0.2)

    async def ensure_topics(self) -> None:
        if self._admin is None:
            raise RuntimeError("KafkaQueueInspector is not started")
        topics = [
            NewTopic(
                name=self._tasks_topic,
                num_partitions=self._num_partitions,
                replication_factor=1,
            ),
            NewTopic(
                name=self._dlq_topic,
                num_partitions=1,
                replication_factor=1,
            ),
        ]
        for topic in topics:
            try:
                await self._admin.create_topics([topic])
            except TopicAlreadyExistsError:
                continue

    async def close(self) -> None:
        if self._probe_consumer is not None:
            await self._probe_consumer.stop()
            self._probe_consumer = None
        if self._admin is not None:
            await self._admin.close()
            self._admin = None

    async def broker_version(self) -> str:
        if self._admin is None:
            raise RuntimeError("KafkaQueueInspector is not started")
        cluster = await self._admin.describe_cluster()
        brokers = cluster.get("brokers", [])
        if not brokers:
            raise ConnectionError("No Kafka brokers available")
        api_version = getattr(self._admin._client, "api_version", None)
        if isinstance(api_version, tuple) and api_version:
            return ".".join(str(part) for part in api_version)
        return f"brokers:{len(brokers)}"

    async def snapshot(self) -> QueueSnapshot:
        if self._admin is None or self._probe_consumer is None:
            raise RuntimeError("KafkaQueueInspector is not started")
        partition_ids = self._probe_consumer.partitions_for_topic(self._tasks_topic)
        if not partition_ids:
            await self._probe_consumer._client.force_metadata_update()
            partition_ids = self._probe_consumer.partitions_for_topic(self._tasks_topic) or set()
        partitions = [TopicPartition(self._tasks_topic, pid) for pid in sorted(partition_ids)]
        if not partitions:
            return QueueSnapshot(lag=0, end_offset=0, committed_offset=0, active_consumers=0)

        end_offsets, (group_offsets, descriptions) = await asyncio.gather(
            self._probe_consumer.end_offsets(partitions),
            self._fetch_group_state(partitions),
        )

        total_end = 0
        total_committed = 0
        total_lag = 0
        for tp in partitions:
            leo = end_offsets.get(tp, 0)
            meta = group_offsets.get(tp)
            committed = max(meta.offset, 0) if meta is not None else 0
            total_end += leo
            total_committed += min(committed, leo)
            total_lag += max(0, leo - committed)

        active_consumers = 0
        for response in descriptions:
            for group in getattr(response, "groups", ()):
                error_code, group_id, state, _, _, members = group[:6]
                if (
                    error_code == 0
                    and group_id == self._consumer_group
                    and state in ACTIVE_GROUP_STATES
                ):
                    active_consumers += len(members)

        return QueueSnapshot(
            lag=total_lag,
            end_offset=total_end,
            committed_offset=total_committed,
            active_consumers=active_consumers,
        )

    async def _fetch_group_state(
        self,
        partitions: list[TopicPartition],
    ) -> tuple[dict[TopicPartition, object], list[object]]:
        if self._admin is None:
            return {}, []
        try:
            offsets, descriptions = await asyncio.gather(
                self._admin.list_consumer_group_offsets(
                    self._consumer_group, partitions=partitions
                ),
                self._admin.describe_consumer_groups([self._consumer_group]),
            )
            return offsets, descriptions
        except (GroupCoordinatorNotAvailableError, CoordinatorLoadInProgressError):
            return {}, []


class BackpressureGate:
    def __init__(
        self,
        inspector: QueueInspector,
        max_queue_depth: int,
        worker_concurrency: int = 4,
        inference_delay_seconds: float = 0.4,
        backoff_base_seconds: float = 0.05,
        backoff_max_seconds: float = 1.0,
    ) -> None:
        self._inspector = inspector
        self._max_queue_depth = max_queue_depth
        self._worker_concurrency = worker_concurrency
        self._inference_delay_seconds = inference_delay_seconds
        self._backoff_base_seconds = backoff_base_seconds
        self._backoff_max_seconds = backoff_max_seconds
        self._in_flight = 0
        self._lock = asyncio.Lock()

    @property
    def max_queue_depth(self) -> int:
        return self._max_queue_depth

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @asynccontextmanager
    async def try_reserve(self) -> AsyncIterator[QueueSnapshot]:
        async with self._lock:
            snapshot = await self._inspector.snapshot()
            current_depth = snapshot.lag + self._in_flight
            if self._max_queue_depth > 0 and current_depth >= self._max_queue_depth:
                retry_after = compute_retry_after(
                    snapshot=snapshot,
                    in_flight=self._in_flight,
                    max_queue_depth=self._max_queue_depth,
                    worker_concurrency=self._worker_concurrency,
                    inference_delay_seconds=self._inference_delay_seconds,
                )
                raise OverloadError(
                    retry_after=retry_after,
                    queue_depth=current_depth,
                    max_queue_depth=self._max_queue_depth,
                )
            self._in_flight += 1
        try:
            yield snapshot
        finally:
            async with self._lock:
                self._in_flight -= 1

    @asynccontextmanager
    async def wait_and_reserve(
        self,
        on_backoff: Callable[[int, int, int, float], None] | None = None,
    ) -> AsyncIterator[ReservationStats]:
        started = time.perf_counter()
        attempts = 0
        while True:
            async with self._lock:
                if self._max_queue_depth == 0:
                    self._in_flight += 1
                    stats = ReservationStats(
                        queue_depth=self._in_flight - 1,
                        waited_seconds=0.0,
                        attempts=0,
                    )
                    break
                snapshot = await self._inspector.snapshot()
                current_depth = snapshot.lag + self._in_flight
                if current_depth < self._max_queue_depth:
                    self._in_flight += 1
                    stats = ReservationStats(
                        queue_depth=current_depth,
                        waited_seconds=time.perf_counter() - started,
                        attempts=attempts,
                    )
                    break
            delay = compute_backoff_delay(
                attempt=attempts,
                base_seconds=self._backoff_base_seconds,
                max_seconds=self._backoff_max_seconds,
            )
            attempts += 1
            if on_backoff is not None:
                on_backoff(attempts, current_depth, self._max_queue_depth, delay)
            await asyncio.sleep(delay)

        try:
            yield stats
        finally:
            async with self._lock:
                self._in_flight -= 1

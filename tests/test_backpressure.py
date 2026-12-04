import asyncio
from types import SimpleNamespace

import pytest
from aiokafka import OffsetAndMetadata, TopicPartition
from aiokafka.errors import TopicAlreadyExistsError

from bookrec.backpressure import (
    BackpressureGate,
    KafkaQueueInspector,
    OverloadError,
    QueueSnapshot,
    compute_backoff_delay,
    compute_retry_after,
)
from tests.conftest import FakeInspector


def test_compute_retry_after_scales_with_workers_and_backlog() -> None:
    one_worker = QueueSnapshot(lag=47, end_offset=47, committed_offset=0, active_consumers=4)
    two_workers = QueueSnapshot(lag=47, end_offset=47, committed_offset=0, active_consumers=8)

    retry_one = compute_retry_after(
        snapshot=one_worker,
        in_flight=0,
        max_queue_depth=40,
        worker_concurrency=4,
        inference_delay_seconds=2.0,
    )
    retry_two = compute_retry_after(
        snapshot=two_workers,
        in_flight=0,
        max_queue_depth=40,
        worker_concurrency=4,
        inference_delay_seconds=2.0,
    )

    assert retry_one == 4
    assert retry_two == 2


def test_compute_retry_after_handles_zero_active_workers() -> None:
    no_workers = QueueSnapshot(lag=10, end_offset=10, committed_offset=0, active_consumers=0)

    retry = compute_retry_after(
        snapshot=no_workers,
        in_flight=1,
        max_queue_depth=10,
        worker_concurrency=4,
        inference_delay_seconds=1.0,
    )

    assert retry == 3


def test_compute_backoff_delay_is_bounded() -> None:
    delay_small = compute_backoff_delay(attempt=0, base_seconds=0.05, max_seconds=1.0)
    delay_large = compute_backoff_delay(attempt=20, base_seconds=0.05, max_seconds=0.5)

    assert 0.04 <= delay_small <= 0.06
    assert 0.4 <= delay_large <= 0.6


async def test_try_reserve_rejects_immediately_at_capacity() -> None:
    inspector = FakeInspector(lag=5, active_consumers=2)
    gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=5,
        worker_concurrency=2,
        inference_delay_seconds=1.0,
    )

    with pytest.raises(OverloadError) as exc_info:
        async with gate.try_reserve():
            pass

    assert exc_info.value.queue_depth == 5
    assert exc_info.value.max_queue_depth == 5
    assert exc_info.value.retry_after >= 1
    assert gate.in_flight == 0


async def test_try_reserve_prevents_concurrent_overshoot() -> None:
    inspector = FakeInspector(lag=4, active_consumers=4)
    gate = BackpressureGate(inspector=inspector, max_queue_depth=5)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def first_caller() -> str:
        async with gate.try_reserve():
            entered.set()
            await release.wait()
            return "admitted"

    task = asyncio.create_task(first_caller())
    await entered.wait()
    assert gate.in_flight == 1

    with pytest.raises(OverloadError):
        async with gate.try_reserve():
            pass

    release.set()
    assert await task == "admitted"
    assert gate.in_flight == 0


async def test_wait_and_reserve_waits_for_capacity_to_drain() -> None:
    inspector = FakeInspector(lag=2, active_consumers=2)
    gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=2,
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.02,
    )

    async def drain_later() -> None:
        await asyncio.sleep(0.03)
        inspector.lag = 1

    drain_task = asyncio.create_task(drain_later())
    async with gate.wait_and_reserve() as stats:
        assert stats.queue_depth == 1
        assert stats.attempts >= 1
        assert stats.waited_seconds >= 0.008
    await drain_task


async def test_wait_and_reserve_unbounded_mode_skips_waiting() -> None:
    inspector = FakeInspector(lag=9999, active_consumers=0)
    gate = BackpressureGate(inspector=inspector, max_queue_depth=0)

    async with gate.wait_and_reserve() as stats:
        assert stats.attempts == 0
        assert stats.waited_seconds == 0.0
    assert gate.max_queue_depth == 0


async def test_kafka_queue_inspector_aggregates_lag_and_active_members() -> None:
    inspector = KafkaQueueInspector(
        bootstrap_servers="localhost:9092",
        tasks_topic="bookrec.tasks",
        dlq_topic="bookrec.tasks.dlq",
        consumer_group="bookrec-workers",
        num_partitions=2,
    )
    tp0 = TopicPartition("bookrec.tasks", 0)
    tp1 = TopicPartition("bookrec.tasks", 1)

    class StubAdmin:
        def __init__(self) -> None:
            self._client = SimpleNamespace(api_version=(3, 7, 0))
            self.created: list[str] = []
            self.closed = False

        async def create_topics(self, topics: list[SimpleNamespace]) -> None:
            name = topics[0].name
            if name in self.created:
                raise TopicAlreadyExistsError()
            self.created.append(name)

        async def describe_cluster(self) -> dict[str, object]:
            return {"brokers": [{"node_id": 1}]}

        async def list_consumer_group_offsets(
            self, _group_id: str, partitions: list[TopicPartition]
        ) -> dict[TopicPartition, OffsetAndMetadata]:
            assert partitions == [tp0, tp1]
            return {
                tp0: OffsetAndMetadata(10, ""),
                tp1: OffsetAndMetadata(-1, ""),
            }

        async def describe_consumer_groups(self, _groups: list[str]) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    groups=[
                        (0, "bookrec-workers", "Stable", "consumer", "range", ["m1", "m2", "m3"])
                    ]
                )
            ]

        async def close(self) -> None:
            self.closed = True

    class StubProbe:
        def __init__(self) -> None:
            self._client = SimpleNamespace(force_metadata_update=self._force)
            self.stopped = False

        async def _force(self) -> None:
            return None

        def partitions_for_topic(self, _topic: str) -> set[int]:
            return {0, 1}

        async def end_offsets(self, _partitions: list[TopicPartition]) -> dict[TopicPartition, int]:
            return {tp0: 15, tp1: 4}

        async def stop(self) -> None:
            self.stopped = True

    admin = StubAdmin()
    probe = StubProbe()
    inspector._admin = admin
    inspector._probe_consumer = probe

    await inspector.ensure_topics()
    await inspector.ensure_topics()
    assert admin.created == ["bookrec.tasks", "bookrec.tasks.dlq"]
    assert await inspector.broker_version() == "3.7.0"

    snap = await inspector.snapshot()
    assert snap.end_offset == 19
    assert snap.committed_offset == 10
    assert snap.lag == 9
    assert snap.active_consumers == 3

    await inspector.close()
    assert admin.closed
    assert probe.stopped

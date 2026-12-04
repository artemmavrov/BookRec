from datetime import UTC, datetime
from uuid import UUID, uuid4

import httpx
import pytest

from bookrec.backpressure import BackpressureGate
from bookrec.config import get_settings
from bookrec.main import app
from bookrec.repository import TaskRepository
from bookrec.schemas import TaskMessage
from tests.conftest import FakeInspector, FakePool, FakeProducerBroker


async def test_create_task_returns_202_and_publishes_message(
    client: httpx.AsyncClient,
    pool: FakePool,
    producer_broker: FakeProducerBroker,
) -> None:
    response = await client.post("/api/v1/tasks", json={"user_id": 4543, "k": 3})

    assert response.status_code == 202
    payload = response.json()
    task_id = UUID(payload["task_id"])
    assert response.headers["Location"] == f"/api/v1/tasks/{task_id}"
    assert payload["user_id"] == 4543
    assert payload["k"] == 3
    assert payload["status"] == "PENDING"

    assert len(producer_broker.published) == 1
    published = producer_broker.published[0]
    assert published["topic"] == "bookrec.tasks"
    decoded = TaskMessage.model_validate_json(published["message"])
    assert decoded.task_id == task_id
    assert decoded.user_id == 4543
    assert decoded.k == 3
    assert pool.tasks[task_id]["status"] == "PENDING"


async def test_get_task_returns_completed_result_and_404_when_missing(
    client: httpx.AsyncClient,
    pool: FakePool,
) -> None:
    missing = await client.get(f"/api/v1/tasks/{uuid4()}")
    assert missing.status_code == 404

    repo = TaskRepository(pool)
    task_id = uuid4()
    created_at = datetime.now(UTC)
    await repo.save_completed(
        task_id=task_id,
        user_id=4543,
        k=1,
        created_at=created_at,
        model_version="2",
        recommendations=[
            {
                "user_id": 4543,
                "rank": 1,
                "book_id": 10,
                "title": "Dune",
                "authors": "Frank Herbert",
                "score": 0.95,
                "cold_start": False,
            }
        ],
        processing_time_ms=12.5,
    )

    found = await client.get(f"/api/v1/tasks/{task_id}")
    assert found.status_code == 200
    data = found.json()
    assert data["status"] == "COMPLETED"
    assert data["model_version"] == "2"
    assert data["recommendations"][0]["title"] == "Dune"


async def test_create_task_sheds_load_with_503_and_leaves_no_pending_records(
    client: httpx.AsyncClient,
    pool: FakePool,
    inspector: FakeInspector,
    producer_broker: FakeProducerBroker,
) -> None:
    inspector.lag = 3
    inspector.active_consumers = 2
    app.state.gate = BackpressureGate(
        inspector=inspector,
        max_queue_depth=3,
        worker_concurrency=2,
        inference_delay_seconds=2.0,
    )

    response = await client.post("/api/v1/tasks", json={"user_id": 42, "k": 5})

    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) == 1
    assert pool.tasks == {}
    assert producer_broker.published == []


async def test_create_task_rolls_back_pending_record_when_broker_publish_fails(
    client: httpx.AsyncClient,
    pool: FakePool,
    producer_broker: FakeProducerBroker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BOOKREC_PUBLISH_TIMEOUT_SECONDS", "2.0")
    get_settings.cache_clear()
    producer_broker.error = ConnectionError("kafka unavailable")

    response = await client.post("/api/v1/tasks", json={"user_id": 77, "k": 5})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "2"
    assert pool.tasks == {}


async def test_create_task_rejects_invalid_payload(client: httpx.AsyncClient) -> None:
    bad_k = await client.post("/api/v1/tasks", json={"user_id": 1, "k": 0})
    bad_type = await client.post("/api/v1/tasks", json={"user_id": "abc", "k": 5})

    assert bad_k.status_code == 422
    assert bad_type.status_code == 422

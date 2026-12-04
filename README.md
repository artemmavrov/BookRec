# BookRec

Async book recommendation platform built with FastAPI, FastStream, Apache Kafka (KRaft), MLflow, and PostgreSQL (`asyncpg`).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/healthz` | Liveness probe outside `/api/v1` for container orchestrators |
| GET | `/api/v1/version` | Application version from installed package metadata |
| GET | `/api/v1/health` | End-to-end health check reporting versions and response times of PostgreSQL and Kafka (`503` if any component is unhealthy) |
| POST | `/api/v1/tasks` | Enqueues an asynchronous recommendation inference task (`202 Accepted` + `Location` header, or `503 Service Unavailable` + `Retry-After` under overload) |
| GET | `/api/v1/tasks/{task_id}` | Returns current task state (`PENDING`, `COMPLETED`, `FAILED`), `model_version`, recommendations, and execution timing |

## Architecture Overview

```
Batch Source (bookrec-source)   External Client (POST /api/v1/tasks)
             │                                   │
             │ adaptive backpressure             │ load shedding (503 + Retry-After)
             ▼                                   ▼
      ┌─────────────────────────────────────────────────┐
      │     Bounded Kafka Topic: bookrec.tasks (8p)     │───► bookrec.tasks.dlq
      └────────────────────────┬────────────────────────┘
                               │ pull (prefetch_count = 4, AckPolicy.MANUAL)
                               ▼
      ┌─────────────────────────────────────────────────┐
      │   FastStream Worker (ThreadPoolExecutor, 4t)    │◄─── MLflow Registry (models:/bookrec-recommender@champion)
      └────────────────────────┬────────────────────────┘
                               │ atomic UPSERT (task_id UUID PRIMARY KEY)
                               ▼
                      PostgreSQL (inference_tasks)
```

- **Source (`bookrec-source`)** and **Worker (`bookrec-worker`)** are independent OS processes / containers that share neither memory nor direct network calls; they interact exclusively through Apache Kafka (`bookrec.tasks`).
- At startup, each worker resolves `models:/<name>@<alias>` (default `models:/bookrec-recommender@champion`) once from the MLflow Model Registry inside its lifespan hook and keeps the loaded pyfunc model in memory for all subsequent messages.
- Inference duration is controlled via `BOOKREC_INFERENCE_DELAY_SECONDS` so experimental load conditions are deterministic and reproducible.

## Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| --- | --- | --- |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | required | PostgreSQL container credentials |
| `BOOKREC_DATABASE_DSN` | required | PostgreSQL DSN used by API and workers |
| `BOOKREC_KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka bootstrap servers (`kafka:29092` inside Compose) |
| `BOOKREC_KAFKA_TASKS_TOPIC` | `bookrec.tasks` | Primary partitioned task topic |
| `BOOKREC_KAFKA_DLQ_TOPIC` | `bookrec.tasks.dlq` | Dead-letter topic for poison or exhausted messages |
| `BOOKREC_KAFKA_CONSUMER_GROUP` | `bookrec-workers` | Worker consumer group ID |
| `BOOKREC_KAFKA_NUM_PARTITIONS` | `8` | Partition count of `bookrec.tasks` enabling horizontal worker scaling |
| `BOOKREC_MAX_QUEUE_DEPTH` | `40` | Maximum allowed uncommitted backlog (`0` disables backpressure for baseline benchmarks) |
| `BOOKREC_WORKER_CONCURRENCY` | `4` | Worker `ThreadPoolExecutor` size |
| `BOOKREC_PREFETCH_COUNT` | `4` | Maximum uncommitted messages prefetched per worker |
| `BOOKREC_INFERENCE_DELAY_SECONDS` | `0.4` | Minimum inference execution time per task in worker thread pool |
| `BOOKREC_MAX_RETRIES` | `3` | Maximum redeliveries before routing a failing message to DLQ |
| `BOOKREC_RETRY_BACKOFF_SECONDS` | `0.2` | Base exponential retry delay before republishing failed tasks |
| `BOOKREC_MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow Tracking Server URL |
| `BOOKREC_MLFLOW_MODEL_NAME` | `bookrec-recommender` | Registered model name in MLflow Model Registry |
| `BOOKREC_MLFLOW_MODEL_ALIAS` | `champion` | Model Registry alias resolved once at worker startup |
| `BOOKREC_SOURCE_FILE` | `../data/ratings.csv` | Input CSV file streamed lazily by `bookrec-source` |
| `BOOKREC_SOURCE_LIMIT` | `200` | Number of tasks generated in a batch run |
| `BOOKREC_LOG_LEVEL` | `INFO` | Log level |
| `BOOKREC_LOG_JSON` | `true` | Structured JSON logs (`true`) or console logs (`false`) |
| `BOOKREC_HEALTH_CHECK_TIMEOUT` | `2.0` | Per-component timeout in `/api/v1/health` |

## Backpressure, Load Shedding, and Reliability Design

### 1. Broker → Worker Backpressure (`prefetch_count` and Event Loop Isolation)

- **Non-blocking inference**: Model inference (`pyfunc.predict` plus configurable `inference_delay_seconds`) runs exclusively inside a bounded `ThreadPoolExecutor(max_workers=W)` via `loop.run_in_executor`. The `asyncio` event loop remains free at all times, so worker `/healthz` probes respond in `< 5 ms` even when all executor threads are 100% saturated.
- **Numerical justification of `prefetch_count = 4`**:
  - Each worker container is provisioned with `1` CPU limit and `W = 4` executor threads (`BOOKREC_WORKER_CONCURRENCY=4`), matching `numpy`/`scipy` sparse CSR operations (which release the GIL) interleaved with PostgreSQL/Kafka network I/O.
  - FastStream's `ConcurrentBetweenPartitionsSubscriber` spawns $C = \min(W, \text{prefetch\_count}) = 4$ partition-assigned `AIOKafkaConsumer` instances in the consumer group, each configured with `max_poll_records` $= \lceil \text{prefetch\_count} / C \rceil = 1$.
  - Total uncommitted records held in worker memory at any instant is therefore strictly bounded by $P = C \times \text{max\_poll\_records} = 4 \times 1 = 4 = W$ — exactly **1 prefetched message per executor thread**.
- **Consequences of misconfiguring `prefetch_count`**:
  - If $P < W$ (e.g., $P = 1, W = 4$): $W - P = 3$ executor threads remain idle, throttling worker throughput to $1 / T_{\text{inf}}$ (25% utilization).
  - If $P > W$ (e.g., $P = 32, W = 4$): $P - W = 28$ uncommitted messages sit idle in worker RAM waiting for a free thread. This inflates worker memory, causes head-of-line latency spikes when scaling out (existing workers hoard records instead of leaving them for newly joined consumers), widens reprocessing blast radius on `SIGKILL`, and risks exceeding Kafka's `max_poll_interval_ms` whenever $(P / W) \cdot T_{\text{inf}} > \text{max\_poll\_interval\_ms}$ (causing consumer group eviction and rebalance storms).

### 2. Worker → Source Backpressure in Apache Kafka

Unlike RabbitMQ (a destructive FIFO queue where `x-max-length` + `x-overflow: reject-publish` NACKs publishes once ready messages hit a limit), **Apache Kafka is a partitioned append-only commit log**. Kafka brokers intentionally decouple `Produce` RPCs from consumer groups so multiple independent consumer groups can read the same topic at different offsets; configuring `retention.bytes` truncates *oldest* log segments (causing silent loss of unprocessed tasks) rather than rejecting new writes.

In a log-based broker, the true queue depth for worker group $G$ on topic $T$ across partitions $p \in P$ is the **consumer group lag**:

$$\text{lag}(T, G) = \sum_{p \in P} \max\bigl(0,\; \text{LogEndOffset}(T, p) - \text{CommittedOffset}(G, T, p)\bigr)$$

**Chosen mechanism (`KafkaQueueInspector` + `BackpressureGate`)**:
1. Producers configure `acks="all"` and `enable_idempotence=True` (Kafka's equivalent of publisher confirms), ensuring every acknowledged publish immediately advances `LogEndOffset` on the broker.
2. Before publishing, `BackpressureGate` queries the Kafka broker and group coordinator directly over persistent binary Kafka RPC connections (`ListOffsetsRequest` + `OffsetFetchRequest`) and adds local `in_flight` reservations under an `asyncio.Lock`.
3. `bookrec-source` streams `ratings.csv` lazily via a Python generator (`iter_user_ids`) in $O(1)$ memory. Whenever $\text{lag} + \text{in\_flight} \ge L_{\max}$ (`BOOKREC_MAX_QUEUE_DEPTH=40`), `wait_and_reserve()` pauses reading the file and sleeps using **exponential backoff with jitter** (`base=0.05s`, `max=1.0s`, `0.8–1.2x` jitter — avoiding busy loops). Once workers commit offsets, lag drops below $L_{\max}$ and the source resumes automatically at the exact aggregate service rate of all active workers.
4. Numerical choice of $L_{\max} = 40$: since Kafka lag includes messages currently executing in workers ($M \cdot P = 2 \times 4 = 8$ for 2 workers) across 8 partitions, $L_{\max} = 40$ ($5\times$ cluster concurrency) prevents partition starvation between poll/commit cycles while strictly capping queued backlog and tail latency.

**Alternatives considered and rejected**:

| Alternative | Reason for Rejection |
| --- | --- |
| **Kafka `retention.bytes` / `retention.ms`** | Deletes old log segments instead of rejecting new writes, silently dropping unprocessed tasks when workers lag |
| **Broker quotas / client token-bucket** | Static **rate limiting**, not backpressure: continues overflowing if workers stop and fails to speed up automatically when a second worker joins |
| **Producer `buffer.memory` + `max.block.ms`** | Reacts only to broker disk/network saturation (>100 MB/s), remaining completely blind to slow downstream ML inference (~10–20 tasks/s) |
| **Polling HTTP Management UI / Prometheus** | External monitoring scrape/cache intervals (5–15s) introduce severe TOCTOU staleness (thousands of overshoot messages per window) and put a UI/metrics service on the critical write path |
| **Dedicated Kafka credit/permit topic** | Suffers from permanent permit leaks or duplication if a producer or worker crashes between consuming/emitting a permit and committing the task offset, eventually deadlocking capacity unless reconciled against `LEO - CommittedOffset` anyway |

**Trade-offs of native Broker Offset RPC and mitigations**:
- *Concurrent callers within one process*: mitigated by atomic `in_flight` reservation under `asyncio.Lock`, preventing concurrent coroutines from racing past $L_{\max}$.
- *Coordinator RPC load while saturated*: mitigated by exponential backoff with jitter (`0.05s -> 1.0s`), keeping broker metadata checks to a few RPCs per second with negligible CPU cost.

### 3. System Boundary: Load Shedding (`POST /api/v1/tasks`)

- External HTTP clients lie outside the pipeline's control loop: the server cannot pause a remote caller's request generator. Holding HTTP connections open until queue capacity frees up would exhaust sockets, connection pools, and memory, turning downstream saturation into a cascading API outage. Returning `503 Service Unavailable` immediately is therefore **load shedding** (deliberately rejecting excess external traffic to protect system latency and availability), whereas slowing down `bookrec-source` without dropping work is **backpressure**.
- **`Retry-After` derivation (Little's Law)**: Using live `active_consumers` ($c$, total active worker consumer slots from Kafka `DescribeGroupsResponse`) and configured `inference_delay_seconds` ($T_{\text{inf}}$), cluster service rate is $\mu = c / T_{\text{inf}}$. To drain $\Delta = (\text{lag} + \text{in\_flight}) - L_{\max} + 1$ tasks so capacity reopens:

$$\text{Retry-After} = \max\left(1,\; \left\lceil \frac{\Delta \cdot T_{\text{inf}}}{c} \right\rceil\right)$$

  (falling back to draining total backlog across `worker_concurrency` if $c = 0$). Adding a second worker doubles $c$ and automatically halves `Retry-After`.
- **Zero orphaned `PENDING` tasks**: Capacity reservation runs *before* touching PostgreSQL. If `try_reserve()` rejects, zero DB rows are written. If `try_reserve()` succeeds, `PENDING` is inserted and `broker.publish` runs under `publish_timeout_seconds`; any publish exception immediately executes `DELETE FROM inference_tasks WHERE task_id = $1 AND status = 'PENDING'` before returning `503`.

### 4. `ack_policy`, Retries, DLQ, Idempotency, and Graceful Shutdown

- **Choice of `AckPolicy.MANUAL`**:
  - FastStream's default for Kafka is `AckPolicy.ACK_FIRST` (commits offset *before* handler execution — `at-most-once`, permanently losing tasks if the worker crashes during inference or DB write).
  - `AckPolicy.ACK` and `AckPolicy.REJECT_ON_ERROR` commit offsets even on unhandled errors, losing failed tasks unless manually redirected.
  - `AckPolicy.NACK_ON_ERROR` seeks back and re-polls a poison message indefinitely on the partition (`infinite requeue`, blocking the entire partition forever).
  - With `AckPolicy.MANUAL`, `await msg.ack()` is called **strictly after** either (a) PostgreSQL commits the inference result, (b) a bounded retry copy is durably acknowledged (`acks="all"`) on `bookrec.tasks` with incremented `x-attempt`, or (c) the exhausted message is durably acknowledged on `bookrec.tasks.dlq`.
- **Bounded retries & DLQ**: Raw bytes (`msg.body`) are validated inside the handler so even malformed non-JSON payloads are caught, retried `BOOKREC_MAX_RETRIES` times with exponential backoff (`0.2s * 2^attempt`), and then published intact to `bookrec.tasks.dlq` with diagnostic headers (`x-attempts`, `x-error-type`, `x-error-message`, `x-original-topic`, `x-failed-at`). Valid tasks that exhaust retries are also marked `FAILED` in PostgreSQL.
- **Storage-level idempotency**: `inference_tasks` enforces `task_id UUID PRIMARY KEY` and persists results via a single atomic statement:
  `INSERT INTO inference_tasks (...) VALUES (...) ON CONFLICT (task_id) DO UPDATE SET ... WHERE inference_tasks.status = 'PENDING'`.
  Duplicate deliveries (e.g., after a worker crash between DB commit and Kafka `ack`) become atomic no-ops without check-then-insert race conditions.
- **Graceful shutdown (`SIGTERM`)**: On `SIGTERM`, `WorkerRuntime.drain()` sets `draining = True` and halts subscriber loops *before* closing `AIOKafkaConsumer` instances. Unaccepted messages remain uncommitted on Kafka, while all in-flight tasks finish inference, write to PostgreSQL, commit their exact offsets, and send clean `LeaveGroup` requests (`stop_grace_period: 35s`).

## Running the Stack and Defense Scenarios

Start the full stack (PostgreSQL, Kafka KRaft, Kafka UI, MLflow Tracking + RustFS, API, and Worker):

```powershell
docker compose --profile mlflow up -d --build
```

- **API**: `http://localhost:8000`
- **Kafka UI**: `http://localhost:8080` (inspect `bookrec.tasks`, `bookrec.tasks.dlq`, and `bookrec-workers` consumer group lag live)
- **MLflow UI**: `http://localhost:5000`

### Common Demo Operations

Submit an async inference task and fetch recommendations:

```powershell
$task = Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/tasks -ContentType 'application/json' -Body '{"user_id":4543,"k":5}'
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/tasks/$($task.task_id)" | ConvertTo-Json -Depth 5
```

Run the batch load source (watch consumer lag cap at `40` in Kafka UI under `Consumers -> bookrec-workers`):

```powershell
uv run bookrec-source --file ..\data\ratings.csv --limit 200 --max-queue-depth 40
```

Scale to a second worker live, perform a graceful `SIGTERM` stop, or simulate a hard `SIGKILL` crash:

```powershell
docker compose --profile mlflow up -d --scale worker=2
docker stop bookrec-worker-2
docker kill --signal=SIGKILL bookrec-worker-1
```

## Experimental Study: Unbounded vs Backpressure Pipeline

All measurements were collected on the live Docker Compose stack (`confluentinc/cp-kafka:7.6.1`, `postgres:16`, `mlflow:3.17.2` serving `models:/bookrec-recommender@champion` `item_knn` v2) over batches of **160 tasks** streamed from `ratings.csv` with `worker_concurrency = 4`, `prefetch_count = 4`, and `inference_delay_seconds = 0.4` (theoretical capacity: **10.0 tasks/s** for 1 worker, **20.0 tasks/s** for 2 workers).

![Kafka Pipeline Backpressure Dynamics](docs/backpressure_experiment.png)

### Summary Comparison

| Scenario | Queue Limit (`L_max`) | Workers (`Slots`) | Peak Queue Depth (`Lag`) | Steady Source Rate (tasks/s) | Batch Wall Time (s) | E2E Latency p50 / p95 / max (s) | Mean Exec Time (s) | Source RSS / Worker Mem (MB) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unbounded (1W)** | `0` (off) | `1` (`4`) | **148** | **143.93** (burst) | 19.07 | 7.82 / 15.95 / **17.37** | 0.401 | 97.9 / 185.3 |
| **Backpressure (1W)** | `40` | `1` (`4`) | **40** | **9.24** | 20.27 | **3.39** / **6.89** / **7.62** | 0.401 | 98.1 / 185.5 |
| **Backpressure (2W)** | `40` | `2` (`8`) | **40** | **19.50** | **10.98** | **1.91** / **3.28** / **4.55** | 0.401 | 98.2 / 367.5 |

### Dynamic Progression Sample (`t` in seconds)

| Time `t` (s) | Unbounded 1W Lag | Backpressure 1W Lag (`rate`) | Backpressure 2W Lag (`rate`) |
| :---: | :---: | :---: | :---: |
| `0.0` | 0 | 0 (`0.0/s`) | 0 (`0.0/s`) |
| `1.2` | **148** (`143.9/s` burst done) | 38 (`44.0/s` initial fill) | 39 (`54.8/s` initial fill) |
| `4.0` | 124 (`0.0/s`) | **38** (`9.6/s` steady) | **37** (`19.2/s` steady) |
| `6.5` | 97 (`0.0/s`) | **37** (`9.9/s` steady) | **37** (`19.5/s` batch published) |
| `11.0` | 52 (`0.0/s`) | **37** (`9.5/s` steady) | **0** (`drained`) |
| `20.2` | 0 (`drained` at `19.1s`) | **0** (`drained`) | 0 |

### Additional Boundary and Reliability Verifications

- **HTTP Load Shedding (`POST /api/v1/tasks`)**: Firing a simultaneous burst of `65` external requests against the bounded queue immediately admitted `25` requests (`202 Accepted`) up to the `40`-task ceiling and shed `40` requests with `503 Service Unavailable` (`Retry-After: 1`), leaving **`0` orphaned `PENDING` rows** once the `25` admitted tasks completed.
- **Graceful `SIGTERM` under load**: Publishing `60` tasks across 2 workers and sending `docker stop bookrec-worker-2` mid-execution drained all accepted in-flight tasks before `LeaveGroup`, resulting in **`60 / 60` completed tasks** in PostgreSQL (`0` lost, `0` duplicated).

### Key Conclusions

1. **Unbounded ingestion degrades tail latency without improving throughput**: Dumping all 160 tasks in `1.11s` (`143.9 tasks/s`) finished the batch in roughly the same wall time (`19.07s` vs `20.27s`, bounded by single-worker service rate $\mu \approx 10\text{ tasks/s}$), but inflated queue depth to `148` ($3.7\times$ higher) and more than doubled end-to-end latency (`p95` rose from `6.89s` to `15.95s`; on a 100,000-row CSV, queue lag and waiting times would grow into hours).
2. **Self-regulating producer speed at constant memory**: With `BOOKREC_MAX_QUEUE_DEPTH=40`, queue lag never exceeded `40`, source RSS remained flat at `~98.1 MB` due to lazy CSV streaming, and steady-state source throughput automatically locked onto single-worker capacity (`9.24 tasks/s`).
3. **Zero-configuration horizontal scaling**: Scaling `--scale worker=2` rebalanced the 8 Kafka partitions across all 8 executor consumers, doubling steady-state source generation rate (`9.24 -> 19.50 tasks/s`, $2.11\times$) and cutting batch completion time nearly in half (`20.27s -> 10.98s`) and `p95` latency to `3.28s` with zero code or rate-limit changes.

## MLflow and ML Pipeline

The `ml` directory is a standalone uv project for EDA, training, and Model Registry management on the [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) dataset (`ratings.csv`, `books.csv`, `to_read.csv` in `../data`), keeping heavy training packages (`implicit`, `matplotlib`) out of runtime images.

```bash
cd ml
uv sync
uv run bookrec-ml eda
uv run bookrec-ml train
uv run bookrec-ml register --top 3
uv run bookrec-ml versions
uv run bookrec-ml alias set champion 2
uv run pytest
```

| Component | Service | Purpose | Address |
| --- | --- | --- | --- |
| Tracking Server | `mlflow` | REST API, UI, and `--serve-artifacts` proxy | `http://localhost:5000` |
| Backend Store | `mlflow-db` | PostgreSQL storing experiments, runs, metrics, and Model Registry | internal (`tracking`) |
| Artifact Store | `artifact-store` | S3-compatible RustFS holding logged models and plots | console `http://localhost:9001` |

### Datasets: source, digest, lineage

- `source`: local file URI (`file:///.../ratings.csv`).
- `digest`: full-frame SHA digest (`bookrec_ml.data.content_digest`) over all rows rather than MLflow's 10,000-row sample digest.
- `lineage`: raw ratings → deduplication → per-user holdout (`seed=42`) → train/test datasets (`derived_from` tag) → run → logged pyfunc model → registered model version → `champion` alias consumed by `bookrec-worker`.

### Model Evaluation Summary

| Run | Model | Preprocessing | NDCG@10 | Recall@10 | Coverage@10 | Fit, s |
| --- | --- | --- | --- | --- | --- | --- |
| `ease` | EASE, λ=500, 200 neighbors | positives | 0.233 | 0.262 | 0.96 | 20.2 |
| `item_knn` | cosine item kNN, 100 neighbors | positives | 0.214 | 0.242 | 0.96 | 1.2 |
| `ease_to_read` | EASE | positives + to-read | 0.205 | 0.225 | 0.88 | 19.7 |
| `als_f128` | ALS, 128 factors | positives | 0.171 | 0.205 | 0.85 | 3.6 |
| `als_f64` | ALS, 64 factors | positives | 0.129 | 0.156 | 0.69 | 3.2 |
| `popularity` | most positive ratings in train | positives | 0.0007 | 0.001 | 0.002 | 0.0 |

## Local Development and Testing

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration" --cov
uv run pytest -m integration -v
```

Unit tests use `FakePool` and FastStream's `TestKafkaBroker` with a 90% minimum coverage gate (`95%+` actual). Integration tests spin up real `confluentinc/cp-kafka:7.6.1` (KRaft) and `postgres:16` containers via Testcontainers to verify queue overflow (`503` + `Retry-After`), backpressure throttling, idempotency, and DLQ routing end-to-end.

## CD

Images are published to `ghcr.io/artemmavrov/bookrec` only after the CI workflow (lint, format, unit coverage, Testcontainers integration tests, non-root `app`/`worker`/`mlflow` image builds, and Compose validation) succeeds:
- Push to `main`: `edge` and `sha-<short>`
- Tag `vX.Y.Z` (verified to match `pyproject.toml`): `X.Y.Z`, `X.Y`, `X`

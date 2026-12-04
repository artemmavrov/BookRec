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
| `LOG_LEVEL` / `BOOKREC_LOG_LEVEL` | `INFO` | Unified log level across API, worker, source, and third-party libraries |
| `BOOKREC_LOG_JSON` | `true` | Structured JSON logs (`true`) or console logs (`false`) |
| `BOOKREC_ENVIRONMENT` | `local` | Environment label (`env` in logs, `deployment.environment.name` in OTel) |
| `OTEL_SERVICE_NAME` | per service | Service name (`bookrec-api`, `bookrec-worker`, `bookrec-source`) |
| `OTEL_RESOURCE_ATTRIBUTES` | `service.version=0.1.0,...` | OTel resource metadata (`service.instance.id` defaults to container hostname) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://otel-collector:4318` | OpenTelemetry Collector OTLP endpoint (empty disables export) |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` | OTLP transport (`http/protobuf` default for resilient DNS reconnects, or `grpc`) |
| `OTEL_TRACES_SAMPLER` | `parentbased_always_on` | Trace sampling strategy (`OTEL_TRACES_SAMPLER_ARG` sets ratio for `traceidratio`) |
| `OTEL_SDK_DISABLED` | `false` | Disables OpenTelemetry SDK completely when set to `true` |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | `admin` / `admin` | Grafana login credentials |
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

Start the application pipeline only (zero observability overhead, logs to `stdout`):

```bash
docker compose up -d
```

Enable observability signals selectively via Compose profiles (`observability/compose.yaml` included from `docker-compose.yml`):

```bash
docker compose --profile logs up -d
docker compose --profile traces up -d
docker compose --profile metrics up -d
docker compose --profile observability up -d
```

- **API**: `http://localhost:8000`
- **Grafana**: `http://localhost:3000` (auto-provisioned datasources, `BookRec Pipeline` dashboard, and alert rules; default `admin` / `admin`)
- **Prometheus**: `http://localhost:9090`
- **Kafka UI**: `http://localhost:8080`
- **MLflow UI**: `http://localhost:5000`

### Common Demo Operations

Submit an async inference task and fetch recommendations:

```powershell
$task = Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/tasks -ContentType 'application/json' -Body '{"user_id":4543,"k":5}'
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/tasks/$($task.task_id)" | ConvertTo-Json -Depth 5
```

Run the batch load source container (streams `ratings.csv` with adaptive backpressure):

```powershell
docker compose --profile load run --rm -e BOOKREC_SOURCE_LIMIT=200 source
```

Scale to a second worker live, perform a graceful `SIGTERM` stop, or simulate a hard `SIGKILL` crash:

```powershell
docker compose --profile observability up -d --no-recreate --scale worker=2
docker kill --signal=SIGTERM bookrec-worker-2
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

## Observability Stack (Logs, Traces, Metrics & Grafana)

All three telemetry signals are completely decoupled from the application: services write structured JSON logs to `stdout` and push traces/metrics over OTLP to OpenTelemetry Collector. Stopping Collector, Loki, Tempo, Prometheus, or Grafana (or running `docker compose up -d` without observability profiles) never blocks or fails the pipeline.

### 1. Stack Selection and Engineering Justification

| Signal | Components | Rationale |
| --- | --- | --- |
| **Logging** | `structlog` (JSON to `stdout`) → **Vector** `0.46.1-alpine` → **Loki** `3.4.2` | `structlog` binds `task_id` via `contextvars`, injects `trace_id`/`span_id` automatically, masks DSN credentials and secret keys, and formats stdlib library loggers (`uvicorn`, `bookrec.faststream`, `aiokafka`) identically. Vector mounts `/var/run/docker.sock:ro`, filters strictly by `com.docker.compose.project`, and extracts only `{service, level, env}` as Loki labels. Loki integrates natively with Grafana (no external plugins required on cold boot) using ~112 MiB combined with Vector instead of ~2–3 GiB for ELK. |
| **Tracing** | **OpenTelemetry SDK** (`FastAPI`, `AsyncPG`, FastStream `KafkaTelemetryMiddleware`) → **OTel Collector** `0.123.0` → **Tempo** `2.7.2` | OTel Collector decouples services from storage and runs `memory_limiter` (`limit_mib: 192`, `spike_limit_mib: 48`) strictly **before** `batch` so OOM protection triggers before buffering batches. Tempo provides low-memory local trace storage with native Grafana `tracesToLogsV2` and Exemplar integration. Default transport is `http/protobuf` (`:4318`) so container restarts cleanly re-resolve DNS on Docker bridge networks without gRPC sticky-IP collisions. |
| **Metrics** | **OTLP Push** (`app`, `worker`, `source` → Collector → **Prometheus** `v3.2.1` OTLP receiver) + **Pull** (`kafka-exporter` `v1.8.0`) | `bookrec-source` is a short-lived batch CLI (10–80s); pure Pull scraping would miss final counters before exit and require a separate Pushgateway. OTLP Push flushes all counters on exit (`MeterProvider.shutdown()`) and lets scaled worker replicas register dynamically with distinct `service_instance_id` without editing `prometheus.yml`, while preserving **Exemplars** (`--enable-feature=exemplar-storage`). Long-lived `kafka-exporter` is pulled every `5s` (`up` health monitoring) and supplies broker-side queue lag and DLQ depth directly from Kafka. |
| **UI & Alerts** | **Grafana** `11.6.0` | 100% file-provisioned (`observability/grafana/provisioning/*` + `dashboards/pipeline.json`) — survives `docker compose down -v && docker compose --profile observability up -d` with zero manual clicks. |

### 2. Logging Schema, Cardinality, and Correlation

- **Unified JSON fields**: `timestamp` (UTC ISO-8601), `level`, `logger`, `message`, `service`, `env`, `instance`, `trace_id`, `span_id`, plus contextual fields (`task_id`, `request_id`, `attempt`, `model_alias`, `model_version`).
- **`task_id` propagation**: API and Source publish `correlation_id` and `x-task-id` Kafka headers; Worker binds `task_id` into `structlog.contextvars` upon entering `handle_task` so every downstream log, retry, and DLQ record carries `task_id` automatically.
- **Secret and noise protection**: `redact_sensitive_data` masks URI passwords (`postgresql://user:***@db:5432/bookrec`) and sensitive keys (`password`, `secret`, `token`, `api_key`, `authorization`). `/healthz` and `/metrics` log at `DEBUG` only (`uvicorn.access` disabled), keeping `INFO` logs clean.
- **Why only `{service, level, env}` are Loki stream labels**: Loki indexes each unique label combination as a separate log stream with its own in-memory chunk buffer. Placing unbounded fields (`task_id`, `trace_id`, `user_id`) in stream labels explodes stream cardinality to millions of 1-line chunks, causing index bloat, high memory pressure, and severe query degradation. Keeping them inside the JSON log body lets Loki compress large streams efficiently while still finding any task in seconds via `{service=~".+"} |= "<task_id>" | json`.

### 3. Distributed Tracing and Sampling Strategy

- **End-to-end trace**: `POST /api/v1/tasks` → `db.create_pending` (`asyncpg` `INSERT`) → `bookrec.tasks publish` (injects W3C `traceparent`) → `bookrec.tasks process` (in `bookrec-worker`, same `trace_id`) → `inference` (explicitly attaches captured OTel context inside `ThreadPoolExecutor` via `run_in_executor_with_context`, tagging `mlflow.model.alias` and `mlflow.model.version`) → `db.save_completed`.
- **Batch source traces**: Each task emitted by `bookrec-source` opens an independent root span (`source.dispatch_task` with fresh `Context()`), preventing multi-thousand-span batch traces. Backpressure waits appear as a child span `source.backpressure_wait` with `queue_full_backoff` span events recording `attempt`, `queue_depth`, and `backoff_seconds`.
- **Errors, retries, DLQ, and 503**: Exceptions set `StatusCode.ERROR` + `record_exception(exc)` and `bookrec.attempt`. Requeued retries and DLQ publishes propagate the original `traceparent`, so every retry attempt, `task.route_to_dlq`, and `db.save_failed` appear in one trace. HTTP `503` load-shedding responses also produce `ERROR` spans.
- **Distinct worker replicas**: `service.instance.id` defaults to each container hostname (`HOSTNAME`), distinguishing `bookrec-worker-1` and `bookrec-worker-2` in Tempo traces, Loki logs, and Prometheus metrics.
- **Sampling choice (`OTEL_TRACES_SAMPLER`)**:
  - **Local / staging stand**: `parentbased_always_on` (100% sampling) so every single task, retry, 503, and defense query is guaranteed to appear in Tempo.
  - **Production at hundreds of tasks/sec**: Head-based `parentbased_traceidratio` (e.g., `OTEL_TRACES_SAMPLER_ARG=0.05`) cuts ingestion cost by 95% at the SDK edge, or better yet, Collector **tail-based sampling** (`tail_sampling` processor) that retains **100% of error / 503 / DLQ traces** and **100% of slow traces** (e.g. latency > p95 SLO) while sampling 1–5% of healthy baseline traces.

### 4. Metrics, Histogram Buckets, and Cardinality Estimate

- **Custom histogram buckets**:
  - `bookrec_worker_inference_duration_seconds`: `(0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75, 1.0, 1.5, 2.5, 5.0)` — densely spaced around `BOOKREC_INFERENCE_DELAY_SECONDS=0.4s` (live verified `p50=0.425s`, `p95=0.4475s`, `p99=0.4495s`), unlike Prometheus defaults (`0.25, 0.5`) that collapse all variance into a single bin.
  - `bookrec_api_request_duration_seconds`: `(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)`.
- **Active time-series cardinality budget** (assuming $I_{\text{api}}=1$, $I_{\text{worker}}=2$, $I_{\text{source}}=1$, $M=1$ model alias/version, $P=8$ Kafka partitions):

| Metric | Type | Labels (cardinality) | Series Formula | Est. Series |
| --- | --- | --- | --- | :---: |
| `bookrec_api_requests_total` | Counter | `method`(2) × `route`(4) × `status_code`(5) × `instance`(1) | $2 \times 4 \times 5 \times 1$ | 40 |
| `bookrec_api_request_duration_seconds` | Histogram | `method`(2) × `route`(4) × `status_code`(5) × (`le`(12)+2) | $40 \times 14$ | 560 |
| `bookrec_source_published_total` | Counter | `instance`(1) | $1$ | 1 |
| `bookrec_source_broker_rejections_total` | Counter | `instance`(1) | $1$ | 1 |
| `bookrec_source_wait_seconds_total` | Counter | `instance`(1) | $1$ | 1 |
| `bookrec_worker_tasks_total` | Counter | `outcome`(3) × `instance`(2) | $3 \times 2$ | 6 |
| `bookrec_worker_inference_duration_seconds` | Histogram | `model_alias`(1) × `model_version`(1) × `instance`(2) × (`le`(15)+2) | $2 \times 17$ | 34 |
| `bookrec_worker_tasks_in_flight` | Gauge | `instance`(2) | $2$ | 2 |
| `bookrec_worker_retries_total` | Counter | `instance`(2) | $2$ | 2 |
| `process_resident_memory_bytes` | Gauge | `service_name` × `instance` (4 app + 2 scraped) | $6$ | 6 |
| `kafka_consumergroup_lag` + DLQ offsets | Gauge | `partition`(8 + 1) × `consumergroup`(1) | $9 \times 3$ | 27 |
| **Total bounded active series** | | | | **~680** |

If `task_id` were mistakenly added as a metric label on a single 6,000-task CSV run, a single counter would spawn **6,000 new series** and a 15-bucket histogram (`+Inf`, `_sum`, `_count`) would spawn $6{,}000 \times 17 = \mathbf{102{,}000}$ **series per batch**, exhausting Prometheus TSDB head memory rapidly.

### 5. Grafana Provisioning, Signal Correlation, and Alerts

- **Correlation**:
  - **Logs → Trace**: Loki datasource `derivedFields` matches `"trace_id":"([0-9a-f]{32})"` and renders a 1-click **Open Trace in Tempo** link.
  - **Trace → Logs**: Tempo datasource `tracesToLogsV2` queries `{service=~".+"} |= "$${__trace.id}"` in Loki, returning cross-service logs for the trace in one click.
  - **Metrics → Trace**: Prometheus datasource `exemplarTraceIdDestinations` links latency histogram exemplars directly to Tempo traces.
- **Provisioned Alert Rules** (`observability/grafana/provisioning/alerting/alerts.yaml`, evaluated every `10s`):
  1. **`QueueNearCapacity`**: `sum(kafka_consumergroup_lag{consumergroup="bookrec-workers", topic="bookrec.tasks"}) > 36` (**>90%** of `max_queue_depth=40`) with **`for: 1m`**. Threshold `90%` warns before HTTP `503` shedding becomes continuous; `for: 1m` prevents flapping on brief transient micro-bursts.
  2. **`DlqMessagesDetected`**: `sum(kafka_topic_partition_current_offset{topic="bookrec.tasks.dlq"} - kafka_topic_partition_oldest_offset{topic="bookrec.tasks.dlq"}) > 0` with **`for: 30s`**. Any message landing in the DLQ signals exhausted retries or schema corruption requiring operator triage; `for: 30s` avoids false alarms on single-scrape metadata transitions while firing promptly during incidents.

### 6. Observability Memory Budget (`docker stats` under sustained 760-task load)

All observability services use pinned image tags (no `latest`), named volumes, 48-hour retention (`--storage.tsdb.retention.time=48h`, Loki `retention_period: 48h`, Tempo `block_retention: 48h`), healthchecks, and explicit memory limits totaling **1,472 MiB (< 1.5 GiB)**.

| Service | Pinned Image | Retention | Memory Limit | Measured RSS under Load | % of Limit |
| --- | --- | :---: | :---: | :---: | :---: |
| `otel-collector` | `otel/opentelemetry-collector-contrib:0.123.0` | stateless | `256 MiB` | `70.51 MiB` | `27.5%` |
| `tempo` | `grafana/tempo:2.7.2` | `48h` | `256 MiB` | `141.70 MiB` | `55.3%` |
| `loki` | `grafana/loki:3.4.2` | `48h` | `256 MiB` | `85.02 MiB` | `33.2%` |
| `vector` | `timberio/vector:0.46.1-alpine` | stateless | `128 MiB` | `27.29 MiB` | `21.3%` |
| `prometheus` | `prom/prometheus:v3.2.1` | `48h` | `256 MiB` | `47.84 MiB` | `18.7%` |
| `kafka-exporter` | `danielqsj/kafka-exporter:v1.8.0` | stateless | `64 MiB` | `16.70 MiB` | `26.1%` |
| `grafana` | `grafana/grafana:11.6.0` | persistent volume | `256 MiB` | `109.70 MiB` | `42.9%` |
| **Observability Total** | | | **1,472 MiB** | **498.76 MiB** | **33.9%** |

### 7. Ready-to-Use Defense Queries (LogQL & PromQL)

- **Find full cross-service history of any task (`task_id`) in Loki**:
  ```logql
  {service=~".+"} |= "<task_id>" | json
  ```
- **Find all errors, DLQ routing events, or graceful shutdown events in Loki**:
  ```logql
  {service=~".+", level="error"}
  {service="bookrec-worker"} |= "task_routed_to_dlq"
  {service="bookrec-worker"} |~ "worker_draining|worker_drained"
  ```
- **Confirm backpressure parity & 2-worker scaling in PromQL** (verified live: 1W `source_rate ≈ 9.0/s` vs `worker_rate ≈ 9.1/s`, peak lag `40`; 2W balanced `50.5% / 49.5%` across both `service_instance_id`s):
  ```promql
  sum(rate(bookrec_source_published_total[30s]))
  sum(rate(bookrec_worker_tasks_total{outcome="ok"}[30s]))
  sum by (service_instance_id) (rate(bookrec_worker_tasks_total{outcome="ok"}[30s]))
  histogram_quantile(0.95, sum by (le) (rate(bookrec_worker_inference_duration_seconds_bucket[1m])))
  ```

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

## Terminal Reading Assistant (Lab 5)

The assistant discusses books from BookRec's recommendation list. The course LLM
gateway serves `bonsai2-27b` through its OpenAI-compatible API. The model decides when
to call `get_recommendations` and how many books to request. The CLI submits a task to
the BookRec API, polls its status, and returns the book titles, authors, and ranks to
the model. Follow-up questions such as “Who wrote the second book?” use the latest
list and recent dialogue.

Run these commands from the BookRec repository with `.env` configured and a model
registered under the `champion` alias. See [MLflow and ML Pipeline](#mlflow-and-ml-pipeline)
for registration on a fresh stack.

```powershell
docker compose up -d
$env:BOOKREC_LLM_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Course gateway API key' -AsSecureString)).Password
uv run --locked bookrec-agent --user-id 4543
```

The personal gateway key is read from `BOOKREC_LLM_API_KEY` in the current shell.
The gateway keeps prompts and responses for 30 days. Keep personal information
and secrets out of the chat. The CLI accepts `--api-url` to point to a different
BookRec API instance.

### Defense Demo

1. Ask “Как ты можешь помочь мне выбрать книгу?” to demonstrate a conversational reply.
2. Ask “Подбери мне три книги.” The CLI shows the BookRec task ID when the API accepts it
   and reports completion when the worker returns the list.
3. Ask “Кто написал вторую книгу?” to demonstrate that the assistant can reference the
   previous result. Use `/books` to see the exact list returned by BookRec.

Each terminal session selects one BookRec user ID. One turn can request a list of up to
10 books. `/reset` clears the conversation and the displayed list. `/exit`, Ctrl+C, and
end-of-input close the session.

### Design Choices

- **One agent.** The same dialogue context governs both the decision to request a
  recommendation task and the discussion of its result. A second agent would introduce
  another model call and require synchronizing the selected list between agents.
- **Text input and output.** Book selection here uses the user's preferences and the
  recommender's structured title, author, and rank. A visual feature would serve
  a different use case, such as identifying a title from a cover photo. The assistant
  draws on the language model's general knowledge when discussing plots and themes.

## Local Development and Testing

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration" --cov
uv run pytest -m integration -v
```

Unit tests use `FakePool`, `InMemorySpanExporter`, `InMemoryMetricReader`, FastStream's `TestKafkaBroker`, and HTTPX mock transports with a 90% minimum coverage gate. Integration tests spin up real `confluentinc/cp-kafka:7.6.1` (KRaft) and `postgres:16` containers via Testcontainers to verify queue overflow (`503` + `Retry-After`), backpressure throttling, idempotency, DLQ routing, and end-to-end W3C `traceparent` propagation.

## CD

Images are published to `ghcr.io/artemmavrov/bookrec` only after the CI workflow (lint, format, unit coverage, Testcontainers integration tests, non-root `app`/`worker`/`mlflow` image builds, and Compose validation) succeeds:
- Push to `main`: `edge` and `sha-<short>`
- Tag `vX.Y.Z` (verified to match `pyproject.toml`): `X.Y.Z`, `X.Y`, `X`

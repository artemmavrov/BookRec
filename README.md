# BookRec

Async web service built with FastAPI and asyncpg, backed by PostgreSQL.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/healthz` | Liveness probe. Does not touch the database and lives outside `/api/v1`, since it is meant for the orchestrator, not for API clients |
| GET | `/api/v1/version` | Application version taken from the installed package metadata |
| GET | `/api/v1/health` | End-to-end check: version and response time of every third-party component. Returns `503` if any component is down |

## Configuration

Copy the example and adjust it if needed:

```
cp .env.example .env
```

| Variable | Default | Description |
| --- | --- | --- |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | required | Credentials used by the `db` service in docker-compose |
| `BOOKREC_DATABASE_DSN` | required | PostgreSQL DSN used by the application |
| `BOOKREC_LOG_LEVEL` | `INFO` | Log level |
| `BOOKREC_LOG_JSON` | `true` | JSON logs when `true`, console format when `false` |
| `BOOKREC_HEALTH_CHECK_TIMEOUT` | `2.0` | Timeout in seconds for a single component check |

## Run with Docker

```
docker compose up --build
```

The application is available at `http://localhost:8000`. PostgreSQL is published only on `127.0.0.1:5433`.

## MLflow

The tracking stack is optional and lives in the `mlflow` compose profile, so `docker compose up` starts only the application and its database.

```
docker compose up -d --build mlflow
docker compose --profile mlflow up -d --build
```

The first command starts only the tracking stack, the second starts it together with the application.

| Component | Service | Purpose | Address |
| --- | --- | --- | --- |
| Tracking Server | `mlflow` | REST API, UI and artifact proxy | `http://localhost:5000` |
| Backend Store | `mlflow-db` | PostgreSQL with experiments, runs, params, metrics, model registry | internal only |
| Artifact Store | `artifact-store` | S3-compatible RustFS holding run artifacts and model files | console on `http://localhost:9001` |
| Bucket bootstrap | `artifact-store-init` | One-shot job creating the bucket if it does not exist | internal only |

Clients only need the tracking URI. The server runs with `--serve-artifacts`, so artifacts are uploaded and downloaded through it and clients never see S3 credentials. The server is configured through `MLFLOW_*` environment variables instead of command line flags, so credentials do not show up in the process list.

| Network | Members | Purpose |
| --- | --- | --- |
| `backend` | `app`, `db` | Application database |
| `tracking` | `mlflow`, `mlflow-db`, `artifact-store`, `artifact-store-init` | Internals of the tracking stack |
| `serving` | `app`, `mlflow` | The application reaches the tracking server at `http://mlflow:5000` and nothing else of the stack |

When the profile is enabled, `app` waits for a healthy `mlflow`. The dependency is declared with `required: false`, so without the profile the application starts on its own.

| Variable | Description |
| --- | --- |
| `MLFLOW_DB_USER`, `MLFLOW_DB_PASSWORD`, `MLFLOW_DB_NAME` | Credentials of the backend store database |
| `ARTIFACT_STORE_ACCESS_KEY`, `ARTIFACT_STORE_SECRET_KEY` | Credentials of the artifact store |
| `MLFLOW_ARTIFACT_BUCKET` | Bucket for artifacts |

MLflow 3 clients try to download artifacts straight from S3 by presigned URLs whenever the server reports an S3 artifact store. The bucket lives at `http://artifact-store:9000`, which only resolves inside the `tracking` network, so every client of this stack must set `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` and `MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD=false` to keep all traffic on the proxy. The `ml` package sets them on import.

## ML pipeline

The `ml` directory is a separate uv project with EDA, training and model registration. Its dependencies (implicit, matplotlib) never reach the service image. Data is the goodbooks-10k sample (`ratings.csv`, `books.csv`, `to_read.csv`) from [zygmuntz/goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k), expected in `../data` relative to the repository (see `ml/config.toml`).

```
cd ml
uv sync
uv run bookrec-ml eda
uv run bookrec-ml train
uv run bookrec-ml register --top 3
uv run bookrec-ml versions
uv run bookrec-ml predict 4543 99999999 --alias champion --k 5
uv run bookrec-ml alias set champion 2
uv run pytest
```

`MLFLOW_TRACKING_URI` overrides `mlflow.tracking_uri` from the config. Runs are declared in `ml/config.toml`: `uv run bookrec-ml train ease item_knn` trains only the listed ones.

### Inference API

Start the tracking stack from the repository root with `docker compose up -d mlflow`.
With the model registered and the `champion` alias set, launch the API from `ml`.

```powershell
uv run --locked bookrec-ml serve
```

In a second PowerShell terminal, call `POST /process`.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/process -ContentType 'application/json' -Body '{"user_id":4543,"k":3}' | ConvertTo-Json -Depth 4
```

`k` defaults to 10 and accepts 1–100. Unknown users receive popular books with `cold_start` set to `true`. The response includes `model_version` from the Model Registry.

To demonstrate a version change, run `uv run bookrec-ml versions` from `ml`, then point `champion` to a different registered version, for example with `uv run bookrec-ml alias set champion 2`. Repeat the request before and after restarting `serve` to see when `model_version` changes. The API resolves the alias once at startup and uses that loaded version for every request. For production, a rolling update can load and warm the new version before routing traffic to it, avoiding model loading during a request and keeping the service available during the switch.

### ML pipeline modules

| Module | Purpose |
| --- | --- |
| `config.py` | Typed view of `config.toml` |
| `data.py` | Loading, deduplication, per-user split, preprocessing variants, MLflow datasets |
| `eda.py` | Statistics, plots and the EDA report |
| `algorithms.py` | Popularity, item kNN, EASE, implicit ALS |
| `serving.py` | `Recommender` (numpy/scipy only) and the pyfunc model, logged as code |
| `evaluation.py`, `diagnostics.py` | Ranking metrics and diagnostic artifacts |
| `train.py`, `registry.py`, `cli.py` | Runs, Model Registry and the command line |
| `api.py` | Startup model loading and `POST /process` |

### What lands in MLflow

| Entity | Content |
| --- | --- |
| Experiment `bookrec-eda` | One run with 6 plots, `eda_summary.json`, `eda_report.md`, statistics as metrics, raw datasets as inputs |
| Experiment `bookrec-recommender` | One run per config entry: params, metrics, `diagnostics/` artifacts, datasets, a logged model |
| Datasets | `goodbooks-10k-ratings` (context `source`), `-train` (`training`), `-test` (`evaluation`), `goodbooks-10k-to-read` (`training`, only for to-read runs) |
| Logged model `recommender` | pyfunc model: `serving.py`, `artifacts/recommender/*.npz`, `artifacts/books.csv`, signature with param `k`, pinned runtime requirements; metrics are linked to the model and the test dataset |
| Registered model `bookrec-recommender` | Versions point to logged models (`source = models:/m-...`) and their runs; aliases `champion` and `challenger` |

### Datasets: source, digest, lineage

- `source` is the file the frame was read from (`file:///.../ratings.csv`, type `local`). Train and test have the same source as the raw ratings because they are derived from it.
- `digest` identifies the content. MLflow's default digest hashes only the first 10,000 rows plus the row count and column names, and `ratings.csv` is sorted by `book_id`, so an edit in the tail would go unnoticed. The pipeline passes its own digest over the whole frame instead (`data.content_digest`, covered by a test).
- Lineage: raw ratings → deduplication → per-user split with `split.seed` → train/test datasets (input tag `derived_from = goodbooks-10k-ratings@<digest>`) → run → logged model → model version → alias. A version of the registered model leads back to its run, the run to the exact dataset digests and split parameters.

### Evaluation protocol

- Ratings ≥ 4 are positive. Duplicated (user, book) pairs are merged into the mean rating rounded half up.
- Per-user random holdout of 20% of ratings for users with at least 5 ratings, seed 42; the test set is the same for every run. Relevant items are positive test ratings. Already rated train items are filtered out of recommendations.
- Primary metric: `ndcg_at_10`. Auxiliary: `recall_at_10`, `precision_at_10`, `map_at_10`, `hit_rate_at_10`, `coverage_at_10`, NDCG per user activity bucket, `top_popularity_decile_share` (popularity bias), `fit_seconds`, `model_size_mb`, `inference_ms_per_user`.
- Hyperparameters are compared on the test split, which is acceptable for a study but optimistic; a production setup would tune on a separate validation split.
- Diagnostics per run: `ndcg_by_activity.png`, `hits_distribution.png`, `recommendation_popularity.png`, `per_user_metrics.csv`, `sample_recommendations.csv`.

### Results

| Run | Model | Preprocessing | NDCG@10 | Recall@10 | Coverage@10 | Top-decile share | Fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ease` | EASE, λ=500, 200 neighbors | positives | 0.233 | 0.262 | 0.96 | 0.05 | 20.2 |
| `item_knn` | cosine item kNN, 100 neighbors | positives | 0.214 | 0.242 | 0.96 | 0.06 | 1.2 |
| `ease_to_read` | EASE | positives + to-read | 0.205 | 0.225 | 0.88 | 0.31 | 19.7 |
| `als_f128` | ALS, 128 factors | positives | 0.171 | 0.205 | 0.85 | 0.03 | 3.6 |
| `als_f64` | ALS, 64 factors | positives | 0.129 | 0.156 | 0.69 | 0.04 | 3.2 |
| `als_f64_all_ratings` | ALS, 64 factors | all ratings | 0.128 | 0.160 | 0.86 | 0.03 | 3.4 |
| `als_f64_to_read` | ALS, 64 factors | positives + to-read | 0.056 | 0.066 | 0.53 | 0.50 | 3.9 |
| `popularity` | most positive ratings in train | positives | 0.0007 | 0.001 | 0.002 | 0.00 | 0.0 |

- The sample caps every book at 100 ratings, so popularity carries almost no signal and the baseline is close to random; all signal is in personal co-occurrence.
- To-read shelves follow the real, uncapped Goodreads popularity: half of the ALS recommendations move to the top popularity decile while the test set stays nearly uniform, and quality drops.
- Treating ratings 1-3 as interactions does not help ALS, but raises coverage.

## Run locally

Requires [uv](https://docs.astral.sh/uv/) and a running PostgreSQL (for example `docker compose up -d db`).

```
uv sync
uv run uvicorn bookrec.main:app --reload
```

## Development

```
uv run ruff check .
uv run ruff format .
uv run pytest --cov
```

Tests do not need a database: the connection pool is replaced with a fake one. Coverage below 90% fails the run.

## CD

The image is published to GitHub Container Registry: `ghcr.io/artemmavrov/bookrec`.

### Triggers

| Event | Result |
| --- | --- |
| Pull request | CI only, nothing is published |
| Push to `main` | CI gate, then image tagged `edge` and `sha-<short>` |
| Push of tag `vX.Y.Z` | CI gate, then image tagged `X.Y.Z`, `X.Y`, `X` |
| Manual run | Same as a push to the selected ref |

The image is built only after the CI workflow (lint, format, tests with coverage, docker build) succeeds.

### Versioning

- The application version lives in `pyproject.toml` and is served by `GET /api/v1/version`.
- A release is a git tag `vX.Y.Z`. The pipeline fails if the tag differs from the `pyproject.toml` version, so the registry tag and the version reported by the app can never diverge.
- `sha-<short>` identifies the exact commit of any image, `edge` always points to the latest `main`.

### Release

```
git tag v0.1.0
git push origin v0.1.0
```

### Pull

```
docker pull ghcr.io/artemmavrov/bookrec:edge
docker pull ghcr.io/artemmavrov/bookrec:0.1.0
```

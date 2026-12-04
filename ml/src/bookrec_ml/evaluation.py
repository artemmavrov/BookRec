import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bookrec_ml.serving import Recommender

ACTIVITY_BINS = [5, 10, 25, 50, 100, np.inf]
ACTIVITY_KEYS = ["5_9", "10_24", "25_49", "50_99", "100_plus"]
ACTIVITY_LABELS = ["5–9", "10–24", "25–49", "50–99", "100+"]
BATCH_SIZE = 2048


@dataclass(frozen=True)
class Evaluation:
    metrics: dict[str, float]
    per_user: pd.DataFrame
    recommendations: np.ndarray


def recommend_all(recommender: Recommender, users: np.ndarray, k: int) -> np.ndarray:
    batches = [
        recommender.recommend(users[start : start + BATCH_SIZE], k)[0]
        for start in range(0, len(users), BATCH_SIZE)
    ]
    return np.concatenate(batches)


def evaluate(
    recommender: Recommender, relevant: pd.DataFrame, activity: pd.Series, k: int
) -> Evaluation:
    users = np.unique(relevant["user_id"].to_numpy())
    started = time.perf_counter()
    recommendations = recommend_all(recommender, users, k)
    elapsed = time.perf_counter() - started

    offset = int(max(recommender.item_ids.max(), relevant["book_id"].max())) + 1
    relevant_keys = relevant["user_id"].to_numpy() * offset + relevant["book_id"].to_numpy()
    hits = np.isin(users[:, np.newaxis] * offset + recommendations, relevant_keys)
    n_relevant = relevant.groupby("user_id").size().reindex(users).to_numpy()
    n_hits = hits.sum(axis=1)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discounts)[np.minimum(n_relevant, k) - 1]
    ndcg = (hits * discounts).sum(axis=1) / ideal
    precision_at_rank = np.cumsum(hits, axis=1) / np.arange(1, k + 1)
    average_precision = (precision_at_rank * hits).sum(axis=1) / np.minimum(n_relevant, k)

    per_user = pd.DataFrame(
        {
            "user_id": users,
            "n_ratings": activity.reindex(users).to_numpy(),
            "n_relevant": n_relevant,
            "hits": n_hits,
            "ndcg": ndcg,
            "recall": n_hits / n_relevant,
            "precision": n_hits / k,
            "average_precision": average_precision,
        }
    )
    per_user["activity"] = pd.cut(
        per_user["n_ratings"], bins=ACTIVITY_BINS, right=False, labels=ACTIVITY_KEYS
    )

    metrics = {
        f"ndcg_at_{k}": float(ndcg.mean()),
        f"recall_at_{k}": float(per_user["recall"].mean()),
        f"precision_at_{k}": float(per_user["precision"].mean()),
        f"map_at_{k}": float(average_precision.mean()),
        f"hit_rate_at_{k}": float((n_hits > 0).mean()),
        f"coverage_at_{k}": float(len(np.unique(recommendations)) / recommender.n_items),
        "evaluated_users": float(len(users)),
        "inference_ms_per_user": float(elapsed * 1000 / len(users)),
    }
    by_activity = per_user.groupby("activity", observed=True)["ndcg"].mean()
    for key, value in by_activity.items():
        metrics[f"ndcg_at_{k}_users_{key}"] = float(value)
    return Evaluation(metrics=metrics, per_user=per_user, recommendations=recommendations)

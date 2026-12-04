from pathlib import Path

import numpy as np
import pandas as pd

from bookrec_ml import plots
from bookrec_ml.data import KEY
from bookrec_ml.evaluation import ACTIVITY_KEYS, ACTIVITY_LABELS, Evaluation

POPULARITY_GROUPS = 10
SAMPLE_USERS = 5
SAMPLE_HISTORY = 5


def plot_ndcg_by_activity(evaluation: Evaluation, k: int, run_name: str, out: Path) -> Path:
    grouped = evaluation.per_user.groupby("activity", observed=False)["ndcg"].agg(["mean", "size"])
    grouped = grouped.reindex(ACTIVITY_KEYS)
    fig, ax = plots.figure(
        f"NDCG@{k} by user activity",
        f"{run_name}; users bucketed by their total number of ratings",
    )
    positions = np.arange(len(ACTIVITY_KEYS))
    plots.bars(
        ax,
        positions,
        grouped["mean"].fillna(0).to_numpy(),
        labels=[f"{value:.3f}" for value in grouped["mean"].fillna(0)],
    )
    ax.set_xticks(
        positions,
        [
            f"{label}\n{size:,.0f} users"
            for label, size in zip(ACTIVITY_LABELS, grouped["size"].fillna(0), strict=True)
        ],
    )
    ax.set_ylabel(f"Mean NDCG@{k}")
    return plots.save(fig, out / "ndcg_by_activity.png")


def plot_hits_distribution(evaluation: Evaluation, k: int, run_name: str, out: Path) -> Path:
    shares = (
        evaluation.per_user["hits"].value_counts(normalize=True).reindex(range(k + 1), fill_value=0)
    )
    fig, ax = plots.figure(
        f"Relevant books among the top {k}",
        f"{run_name}; share of evaluated users by the number of hits",
    )
    plots.bars(
        ax,
        shares.index,
        shares.values,
        labels=[f"{value:.0%}" if value >= 0.005 else "" for value in shares],
    )
    ax.set_xticks(shares.index)
    ax.set_xlabel(f"Hits in top {k}")
    ax.yaxis.set_major_formatter(plots.PERCENT)
    return plots.save(fig, out / "hits_distribution.png")


def popularity_groups(books: pd.DataFrame) -> pd.Series:
    ranks = books["ratings_count"].rank(ascending=False, method="first")
    groups = np.ceil(ranks / len(books) * POPULARITY_GROUPS).astype(int)
    return pd.Series(groups.to_numpy(), index=books["id"].to_numpy())


def plot_recommendation_popularity(
    evaluation: Evaluation, books: pd.DataFrame, run_name: str, out: Path
) -> tuple[Path, float]:
    groups = popularity_groups(books)
    recommended = groups.reindex(evaluation.recommendations.ravel()).to_numpy()
    shares = (
        pd.Series(recommended)
        .value_counts(normalize=True)
        .reindex(range(1, POPULARITY_GROUPS + 1), fill_value=0)
    )
    fig, ax = plots.figure(
        "Popularity of recommended books",
        f"{run_name}; share of recommendations by Goodreads popularity decile, 1 = most popular",
    )
    plots.bars(ax, shares.index, shares.values)
    ax.axhline(1 / POPULARITY_GROUPS, color=plots.REFERENCE, linewidth=1)
    ax.annotate(
        "uniform",
        (POPULARITY_GROUPS + 0.4, 1 / POPULARITY_GROUPS),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        color=plots.TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xticks(shares.index)
    ax.set_xlabel("Goodreads popularity decile")
    ax.yaxis.set_major_formatter(plots.PERCENT)
    return plots.save(fig, out / "recommendation_popularity.png"), float(shares.iloc[0])


def sample_recommendations(
    evaluation: Evaluation,
    train: pd.DataFrame,
    relevant: pd.DataFrame,
    books: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    per_user = evaluation.per_user
    candidates = per_user[per_user["n_ratings"] >= 10]["user_id"].to_numpy()
    users = np.sort(
        np.random.default_rng(seed).choice(candidates, size=SAMPLE_USERS, replace=False)
    )
    titles = books.set_index("id")[["title", "authors"]]
    relevant_keys = set(map(tuple, relevant[KEY].to_numpy()))
    position = {user: index for index, user in enumerate(per_user["user_id"].to_numpy())}
    rows = []
    for user in users:
        history = (
            train[train["user_id"] == user]
            .sort_values("rating", ascending=False)
            .head(SAMPLE_HISTORY)
        )
        for _, item in history.iterrows():
            rows.append(
                {
                    "user_id": user,
                    "section": "history",
                    "rank": None,
                    "book_id": item["book_id"],
                    "rating": item["rating"],
                    "hit": None,
                }
            )
        for rank, book in enumerate(evaluation.recommendations[position[user]], start=1):
            rows.append(
                {
                    "user_id": user,
                    "section": "recommendation",
                    "rank": rank,
                    "book_id": book,
                    "rating": None,
                    "hit": (user, book) in relevant_keys,
                }
            )
    frame = pd.DataFrame(rows)
    return frame.join(titles, on="book_id")


def write_diagnostics(
    evaluation: Evaluation,
    train: pd.DataFrame,
    relevant: pd.DataFrame,
    books: pd.DataFrame,
    k: int,
    run_name: str,
    seed: int,
    out: Path,
) -> dict[str, float]:
    out.mkdir(parents=True, exist_ok=True)
    plot_ndcg_by_activity(evaluation, k, run_name, out)
    plot_hits_distribution(evaluation, k, run_name, out)
    _, top_decile_share = plot_recommendation_popularity(evaluation, books, run_name, out)
    evaluation.per_user.to_csv(out / "per_user_metrics.csv", index=False)
    sample_recommendations(evaluation, train, relevant, books, seed).to_csv(
        out / "sample_recommendations.csv", index=False
    )
    return {"top_popularity_decile_share": top_decile_share}

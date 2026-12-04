import json
import logging
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from bookrec_ml import plots
from bookrec_ml.config import Config
from bookrec_ml.data import (
    BOOKS_FILE,
    KEY,
    RATINGS_FILE,
    TO_READ_FILE,
    deduplicate,
    load_books,
    load_ratings,
    load_to_read,
    to_dataset,
)

log = logging.getLogger(__name__)

MIN_USER_RATINGS_FOR_BIAS = 5
REPORT_TEMPLATE = Path(__file__).with_name("eda_report.md")


def lorenz(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(values)[::-1].astype(np.float64)
    share_items = np.arange(1, len(ordered) + 1) / len(ordered)
    share_volume = np.cumsum(ordered) / ordered.sum()
    return np.concatenate([[0.0], share_items]), np.concatenate([[0.0], share_volume])


def gini(values: np.ndarray) -> float:
    ordered = np.sort(values).astype(np.float64)
    n = len(ordered)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(ordered) / (n * ordered.sum()))


def compute_stats(
    raw: pd.DataFrame,
    ratings: pd.DataFrame,
    books: pd.DataFrame,
    to_read: pd.DataFrame,
    threshold: int,
) -> dict[str, float]:
    per_user = ratings.groupby("user_id").size()
    per_book = ratings.groupby("book_id").size()
    user_mean = ratings.groupby("user_id")["rating"].mean()[per_user >= MIN_USER_RATINGS_FOR_BIAS]
    sample_mean = ratings.groupby("book_id")["rating"].mean()
    global_mean = books.set_index("id")["average_rating"].reindex(sample_mean.index)
    global_count = books["ratings_count"].to_numpy()
    rated_pairs = to_read.merge(ratings[KEY], on=KEY, how="inner")
    return {
        "n_ratings_raw": float(len(raw)),
        "n_ratings": float(len(ratings)),
        "n_users": float(ratings["user_id"].nunique()),
        "n_books": float(ratings["book_id"].nunique()),
        "density": float(len(ratings) / (per_user.size * per_book.size)),
        "duplicate_pairs": float(raw.duplicated(KEY).sum()),
        "conflicting_pairs": float(raw.groupby(KEY)["rating"].nunique().gt(1).sum()),
        "positive_share": float((ratings["rating"] >= threshold).mean()),
        "mean_rating": float(ratings["rating"].mean()),
        "median_ratings_per_user": float(per_user.median()),
        "share_users_below_5": float((per_user < 5).mean()),
        "max_ratings_per_user": float(per_user.max()),
        "median_ratings_per_book": float(per_book.median()),
        "max_ratings_per_book": float(per_book.max()),
        "share_books_at_cap": float((per_book >= per_book.max() - 1).mean()),
        "gini_sample_popularity": gini(per_book.to_numpy()),
        "gini_global_popularity": gini(global_count),
        "user_mean_rating_std": float(user_mean.std()),
        "sample_global_rating_corr": float(sample_mean.corr(global_mean)),
        "to_read_rows": float(len(to_read)),
        "to_read_users": float(to_read["user_id"].nunique()),
        "to_read_users_without_ratings": float(
            (~to_read["user_id"].drop_duplicates().isin(per_user.index)).sum()
        ),
        "to_read_rated_overlap": float(len(rated_pairs)),
    }


def plot_rating_distribution(ratings: pd.DataFrame, threshold: int, out: Path) -> Path:
    shares = ratings["rating"].value_counts(normalize=True).sort_index()
    positive = shares[shares.index >= threshold].sum()
    fig, ax = plots.figure(
        "Ratings are skewed towards 4 and 5",
        f"Share of ratings by value; ratings ≥ {threshold} are positive ({positive:.0%})",
    )
    colors = [plots.SERIES[0] if value >= threshold else plots.REFERENCE for value in shares.index]
    for value, share, color in zip(shares.index, shares.values, colors, strict=True):
        plots.bars(ax, [value], [share], color=color, labels=[f"{share:.1%}"])
    ax.set_xticks(shares.index)
    ax.set_xlabel("Rating")
    ax.yaxis.set_major_formatter(plots.PERCENT)
    return plots.save(fig, out / "rating_distribution.png")


def plot_ratings_per_user(ratings: pd.DataFrame, out: Path) -> Path:
    per_user = ratings.groupby("user_id").size()
    edges = np.arange(0, per_user.max() + 5, 5)
    counts, _ = np.histogram(per_user, bins=edges)
    median = per_user.median()
    fig, ax = plots.figure(
        "Most users rated only a handful of books",
        f"Users by number of ratings, bins of 5; median {median:.0f}, "
        f"{(per_user < 5).mean():.0%} of users have fewer than 5 ratings",
    )
    plots.bars(ax, edges[:-1] + 2.5, counts, width=4.2)
    ax.axvline(median, color=plots.TEXT_SECONDARY, linewidth=1)
    ax.annotate(
        f"median {median:.0f}",
        (median, counts.max()),
        xytext=(6, -12),
        textcoords="offset points",
        color=plots.TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xlabel("Ratings per user")
    ax.set_ylabel("Users")
    ax.yaxis.set_major_formatter(plots.THOUSANDS)
    return plots.save(fig, out / "ratings_per_user.png")


def plot_ratings_per_book(ratings: pd.DataFrame, out: Path) -> Path:
    per_book = ratings.groupby("book_id").size()
    counts = per_book.value_counts().sort_index()
    capped = (per_book >= per_book.max() - 1).mean()
    fig, ax = plots.figure(
        "Every book has at most 100 ratings in the sample",
        f"Books by number of ratings; {capped:.0%} of books sit at the cap, "
        "so in-sample popularity is flat",
    )
    plots.bars(ax, counts.index, counts.values, width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Ratings per book")
    ax.set_ylabel("Books (log scale)")
    return plots.save(fig, out / "ratings_per_book.png")


def plot_popularity_concentration(ratings: pd.DataFrame, books: pd.DataFrame, out: Path) -> Path:
    sample_x, sample_y = lorenz(ratings.groupby("book_id").size().to_numpy())
    global_x, global_y = lorenz(books["ratings_count"].to_numpy())
    fig, ax = plots.figure(
        "The sample hides the real popularity long tail",
        "Cumulative share of ratings covered by the most popular share of books",
    )
    ax.plot([0, 1], [0, 1], color=plots.REFERENCE, linewidth=1, label="Uniform popularity")
    ax.plot(global_x, global_y, color=plots.SERIES[1], label="Goodreads ratings_count")
    ax.plot(sample_x, sample_y, color=plots.SERIES[0], label="Sample ratings.csv")
    top_decile = global_y[np.searchsorted(global_x, 0.1)]
    ax.scatter([0.1], [top_decile], s=40, color=plots.SERIES[1], edgecolors=plots.SURFACE, zorder=3)
    ax.annotate(
        f"top 10% of books hold {top_decile:.0%} of Goodreads ratings",
        (0.1, top_decile),
        xytext=(10, -14),
        textcoords="offset points",
        color=plots.TEXT_PRIMARY,
        fontsize=9,
    )
    ax.set_xlabel("Share of books, most popular first")
    ax.set_ylabel("Share of ratings")
    ax.xaxis.set_major_formatter(plots.PERCENT)
    ax.yaxis.set_major_formatter(plots.PERCENT)
    ax.grid(True, axis="both")
    ax.legend(loc="lower right")
    return plots.save(fig, out / "popularity_concentration.png")


def plot_user_mean_rating(ratings: pd.DataFrame, out: Path) -> Path:
    per_user = ratings.groupby("user_id")["rating"].agg(["mean", "size"])
    means = per_user[per_user["size"] >= MIN_USER_RATINGS_FOR_BIAS]["mean"]
    edges = np.arange(1.0, 5.01, 0.2)
    counts, _ = np.histogram(means, bins=edges)
    fig, ax = plots.figure(
        "Users differ in how generous they are",
        f"Users with at least {MIN_USER_RATINGS_FOR_BIAS} ratings by their mean rating; "
        f"std {means.std():.2f}",
    )
    plots.bars(ax, edges[:-1] + 0.1, counts, width=0.17)
    ax.set_xlabel("Mean rating of a user")
    ax.set_ylabel("Users")
    ax.yaxis.set_major_formatter(plots.THOUSANDS)
    return plots.save(fig, out / "user_mean_rating.png")


def plot_sample_vs_global(ratings: pd.DataFrame, books: pd.DataFrame, out: Path) -> Path:
    sample_mean = ratings.groupby("book_id")["rating"].mean()
    global_mean = books.set_index("id")["average_rating"].reindex(sample_mean.index)
    corr = sample_mean.corr(global_mean)
    fig, ax = plots.figure(
        "Sample ratings agree with Goodreads averages",
        f"Mean rating per book in the sample vs Goodreads average_rating; Pearson r = {corr:.2f}",
        size=(6.5, 6),
    )
    ax.plot([1, 5], [1, 5], color=plots.REFERENCE, linewidth=1)
    ax.scatter(global_mean, sample_mean, s=6, color=plots.SERIES[0], alpha=0.35, linewidths=0)
    ax.set_xlim(2.4, 5)
    ax.set_ylim(1.5, 5)
    ax.set_xlabel("Goodreads average_rating")
    ax.set_ylabel("Mean rating in the sample")
    ax.grid(True, axis="both")
    return plots.save(fig, out / "sample_vs_global_rating.png")


def render_report(stats: dict[str, float], threshold: int, min_user_ratings: int) -> str:
    template = REPORT_TEMPLATE.read_text(encoding="utf-8")
    return template.format_map(
        {**stats, "positive_threshold": threshold, "min_user_ratings": min_user_ratings}
    )


def run_eda(config: Config) -> str:
    data_dir = config.data.dir
    threshold = config.data.positive_threshold
    raw = load_ratings(data_dir)
    ratings = deduplicate(raw)
    books = load_books(data_dir)
    to_read = load_to_read(data_dir)
    stats = compute_stats(raw, ratings, books, to_read, threshold)

    mlflow.set_experiment(config.mlflow.eda_experiment)
    with (
        mlflow.start_run(run_name="eda-goodbooks-10k") as run,
        tempfile.TemporaryDirectory() as tmp,
    ):
        out = Path(tmp)
        mlflow.set_tag("stage", "eda")
        mlflow.log_input(
            to_dataset(raw, "goodbooks-10k-ratings", data_dir / RATINGS_FILE, "rating"),
            context="eda",
        )
        mlflow.log_input(
            to_dataset(books, "goodbooks-10k-books", data_dir / BOOKS_FILE), context="eda"
        )
        mlflow.log_input(
            to_dataset(to_read, "goodbooks-10k-to-read-raw", data_dir / TO_READ_FILE), context="eda"
        )
        mlflow.log_params(
            {
                "data.upstream": config.data.upstream,
                "data.positive_threshold": threshold,
                "split.min_user_ratings": config.split.min_user_ratings,
            }
        )
        mlflow.log_metrics(stats)
        plot_rating_distribution(ratings, threshold, out)
        plot_ratings_per_user(ratings, out)
        plot_ratings_per_book(ratings, out)
        plot_popularity_concentration(ratings, books, out)
        plot_user_mean_rating(ratings, out)
        plot_sample_vs_global(ratings, books, out)
        mlflow.log_artifacts(str(out), artifact_path="plots")
        mlflow.log_dict(stats, "eda_summary.json")
        mlflow.log_text(
            render_report(stats, threshold, config.split.min_user_ratings), "eda_report.md"
        )
        log.info("EDA logged to run %s: %s", run.info.run_id, json.dumps(stats))
        return run.info.run_id

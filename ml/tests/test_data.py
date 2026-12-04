import pandas as pd
import pytest
from mlflow.data.digest_utils import compute_pandas_digest

from bookrec_ml.config import DataConfig, SplitConfig
from bookrec_ml.data import (
    PreparedData,
    build_history,
    content_digest,
    deduplicate,
    exclude_rated,
    split_ratings,
)

SPLIT = SplitConfig(seed=42, test_fraction=0.2, min_user_ratings=5)


def make_ratings(n_users: int = 20, per_user: int = 10) -> pd.DataFrame:
    rows = [
        {"user_id": user, "book_id": book, "rating": 1 + (user + book) % 5}
        for user in range(1, n_users + 1)
        for book in range(1, per_user + 1)
    ]
    return pd.DataFrame(rows)


def test_deduplicate_rounds_mean_half_up():
    raw = pd.DataFrame(
        {"user_id": [1, 1, 1, 1, 2], "book_id": [5, 5, 6, 6, 5], "rating": [3, 4, 4, 5, 2]}
    )
    result = deduplicate(raw)
    assert result.to_dict("records") == [
        {"user_id": 1, "book_id": 5, "rating": 4},
        {"user_id": 1, "book_id": 6, "rating": 5},
        {"user_id": 2, "book_id": 5, "rating": 2},
    ]


def test_split_is_deterministic_and_disjoint():
    ratings = make_ratings()
    train, test = split_ratings(ratings, SPLIT)
    train_again, test_again = split_ratings(ratings, SPLIT)
    assert train.equals(train_again) and test.equals(test_again)
    assert len(train) + len(test) == len(ratings)
    assert train.merge(test, on=["user_id", "book_id"]).empty
    assert test.groupby("user_id").size().eq(2).all()


def test_light_users_stay_in_train():
    ratings = pd.concat([make_ratings(n_users=3, per_user=4), make_ratings(n_users=1, per_user=8)])
    ratings = ratings.drop_duplicates(["user_id", "book_id"])
    train, test = split_ratings(ratings, SPLIT)
    assert set(test["user_id"]) == {1}
    assert set(train["user_id"]) == {1, 2, 3}


def test_exclude_rated_drops_overlap():
    to_read = pd.DataFrame({"user_id": [1, 1, 2], "book_id": [5, 6, 5]})
    ratings = pd.DataFrame({"user_id": [1], "book_id": [5], "rating": [4]})
    assert exclude_rated(to_read, ratings).to_dict("records") == [
        {"user_id": 1, "book_id": 6},
        {"user_id": 2, "book_id": 5},
    ]


@pytest.mark.parametrize(
    ("preprocessing", "expected"),
    [("positives", 2), ("all_ratings", 3), ("positives_to_read", 3)],
)
def test_build_history(preprocessing, expected):
    train = pd.DataFrame({"user_id": [1, 1, 2], "book_id": [5, 6, 5], "rating": [5, 2, 4]})
    to_read = pd.DataFrame({"user_id": [2], "book_id": [7]})
    data = PreparedData(
        ratings=train, train=train, test=train.head(0), to_read=to_read, books=None, datasets={}
    )
    config = DataConfig(dir=None, upstream="", positive_threshold=4, to_read_weight=0.5)
    history = build_history(data, preprocessing, config)
    assert len(history) == expected
    if preprocessing == "positives_to_read":
        assert history["weight"].tolist() == [1.0, 1.0, 0.5]


def test_content_digest_sees_changes_beyond_mlflow_sample():
    ratings = make_ratings(n_users=1100, per_user=10)
    changed = ratings.copy()
    changed.loc[changed.index[-1], "rating"] = 6 - changed["rating"].iloc[-1]
    assert compute_pandas_digest(ratings) == compute_pandas_digest(changed)
    assert content_digest(ratings) != content_digest(changed)

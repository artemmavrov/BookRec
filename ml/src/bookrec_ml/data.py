import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlflow.data.dataset_source import DatasetSource
from mlflow.data.dataset_source_registry import resolve_dataset_source
from mlflow.data.pandas_dataset import PandasDataset

from bookrec_ml.config import Config, DataConfig, SplitConfig

RATINGS_FILE = "ratings.csv"
BOOKS_FILE = "books.csv"
TO_READ_FILE = "to_read.csv"
KEY = ["user_id", "book_id"]


@dataclass(frozen=True)
class PreparedData:
    ratings: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    to_read: pd.DataFrame
    books: pd.DataFrame
    datasets: dict[str, PandasDataset]


def load_ratings(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / RATINGS_FILE, dtype="int64")


def load_to_read(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / TO_READ_FILE, dtype="int64")


def load_books(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / BOOKS_FILE)


def content_digest(df: pd.DataFrame) -> str:
    sha = hashlib.sha256()
    sha.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    sha.update(",".join(map(str, df.columns)).encode())
    return sha.hexdigest()[:12]


def file_source(path: Path) -> DatasetSource:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*can be interpreted in multiple ways.*")
        return resolve_dataset_source(path.resolve().as_uri())


def to_dataset(
    df: pd.DataFrame, name: str, source: Path, targets: str | None = None
) -> PandasDataset:
    return mlflow.data.from_pandas(
        df, source=file_source(source), name=name, targets=targets, digest=content_digest(df)
    )


def deduplicate(ratings: pd.DataFrame) -> pd.DataFrame:
    grouped = ratings.groupby(KEY, as_index=False, sort=True)["rating"].mean()
    grouped["rating"] = np.floor(grouped["rating"] + 0.5).astype("int64")
    return grouped


def split_ratings(ratings: pd.DataFrame, split: SplitConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(split.seed)
    order = np.lexsort((rng.random(len(ratings)), ratings["user_id"].to_numpy()))
    shuffled = ratings.iloc[order].reset_index(drop=True)
    position = shuffled.groupby("user_id").cumcount().to_numpy()
    counts = shuffled.groupby("user_id")["user_id"].transform("size").to_numpy()
    n_test = np.where(
        counts >= split.min_user_ratings,
        np.maximum(1, np.round(counts * split.test_fraction)),
        0,
    )
    is_test = position < n_test
    train = shuffled[~is_test].sort_values(KEY).reset_index(drop=True)
    test = shuffled[is_test].sort_values(KEY).reset_index(drop=True)
    return train, test


def exclude_rated(to_read: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    merged = to_read.merge(ratings[KEY], on=KEY, how="left", indicator=True)
    unread = merged[merged["_merge"] == "left_only"][KEY]
    return unread.drop_duplicates().sort_values(KEY).reset_index(drop=True)


def prepare(config: Config) -> PreparedData:
    data_dir = config.data.dir
    ratings_path = data_dir / RATINGS_FILE
    to_read_path = data_dir / TO_READ_FILE
    raw = load_ratings(data_dir)
    ratings = deduplicate(raw)
    train, test = split_ratings(ratings, config.split)
    to_read = exclude_rated(load_to_read(data_dir), ratings)
    datasets = {
        "raw": to_dataset(raw, "goodbooks-10k-ratings", ratings_path, targets="rating"),
        "train": to_dataset(train, "goodbooks-10k-ratings-train", ratings_path, targets="rating"),
        "test": to_dataset(test, "goodbooks-10k-ratings-test", ratings_path, targets="rating"),
        "to_read": to_dataset(to_read, "goodbooks-10k-to-read", to_read_path),
    }
    return PreparedData(
        ratings=ratings,
        train=train,
        test=test,
        to_read=to_read,
        books=load_books(data_dir),
        datasets=datasets,
    )


def build_history(data: PreparedData, preprocessing: str, config: DataConfig) -> pd.DataFrame:
    positives = data.train[data.train["rating"] >= config.positive_threshold][KEY]
    if preprocessing == "positives":
        frames = [positives.assign(weight=1.0)]
    elif preprocessing == "all_ratings":
        frames = [data.train[KEY].assign(weight=1.0)]
    elif preprocessing == "positives_to_read":
        frames = [positives.assign(weight=1.0), data.to_read.assign(weight=config.to_read_weight)]
    else:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return pd.concat(frames, ignore_index=True)


def uses_to_read(preprocessing: str) -> bool:
    return preprocessing == "positives_to_read"


def to_csr(
    frame: pd.DataFrame,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    value_column: str | None = None,
) -> sp.csr_matrix:
    rows = np.searchsorted(user_ids, frame["user_id"].to_numpy())
    cols = np.searchsorted(item_ids, frame["book_id"].to_numpy())
    if value_column is None:
        values = np.ones(len(frame), dtype=np.float32)
    else:
        values = frame[value_column].to_numpy(dtype=np.float32)
    matrix = sp.csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    matrix.sum_duplicates()
    return matrix

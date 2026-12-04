import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlflow.pyfunc import PythonModel

FORMAT_VERSION = 1
DEFAULT_K = 10
MAX_K = 100
KINDS = ("popularity", "item_item", "factors")
TIE_BREAKER_SCALE = 1e-6


class Recommender:
    def __init__(
        self,
        kind: str,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        seen: sp.csr_matrix,
        popularity: np.ndarray,
        history: sp.csr_matrix | None = None,
        similarity: sp.csr_matrix | None = None,
        user_factors: np.ndarray | None = None,
        item_factors: np.ndarray | None = None,
    ):
        if kind not in KINDS:
            raise ValueError(f"Unknown recommender kind: {kind}")
        self.kind = kind
        self.user_ids = np.asarray(user_ids, dtype=np.int64)
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        self.seen = seen.tocsr()
        self.popularity = np.asarray(popularity, dtype=np.float32)
        self.history = history
        self.similarity = similarity
        self.user_factors = user_factors
        self.item_factors = item_factors
        peak = self.popularity.max(initial=0.0)
        scale = TIE_BREAKER_SCALE / peak if peak > 0 else 0.0
        self.tie_breaker = (self.popularity * scale).astype(np.float32)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def user_index(self, user_ids: np.ndarray) -> np.ndarray:
        user_ids = np.asarray(user_ids, dtype=np.int64)
        position = np.minimum(np.searchsorted(self.user_ids, user_ids), len(self.user_ids) - 1)
        return np.where(self.user_ids[position] == user_ids, position, -1)

    def _known_scores(self, index: np.ndarray) -> np.ndarray:
        if self.kind == "factors":
            return self.user_factors[index] @ self.item_factors.T
        if self.kind == "item_item":
            return (self.history[index] @ self.similarity).toarray()
        return np.tile(self.popularity, (len(index), 1))

    def score(self, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = self.user_index(user_ids)
        known = index >= 0
        scores = np.empty((len(index), self.n_items), dtype=np.float32)
        scores[~known] = self.popularity
        if known.any():
            known_index = index[known]
            scores[known] = self._known_scores(known_index) + self.tie_breaker
            seen = self.seen[known_index].tocoo()
            scores[np.flatnonzero(known)[seen.row], seen.col] = -np.inf
        return scores, known

    def recommend(self, user_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = min(k, self.n_items)
        scores, known = self.score(user_ids)
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        return self.item_ids[top], top_scores, known

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        arrays = {
            "user_ids": self.user_ids,
            "item_ids": self.item_ids,
            "popularity": self.popularity,
        }
        if self.kind == "factors":
            arrays["user_factors"] = self.user_factors
            arrays["item_factors"] = self.item_factors
        np.savez_compressed(path / "arrays.npz", **arrays)
        sp.save_npz(path / "seen.npz", self.seen)
        if self.kind == "item_item":
            sp.save_npz(path / "history.npz", self.history)
            sp.save_npz(path / "similarity.npz", self.similarity)
        meta = {"format_version": FORMAT_VERSION, "kind": self.kind}
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Recommender":
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"Unsupported recommender format: {meta['format_version']}")
        with np.load(path / "arrays.npz") as arrays:
            kwargs = {name: arrays[name] for name in arrays.files}
        kwargs["seen"] = sp.load_npz(path / "seen.npz").tocsr()
        if meta["kind"] == "item_item":
            kwargs["history"] = sp.load_npz(path / "history.npz").tocsr()
            kwargs["similarity"] = sp.load_npz(path / "similarity.npz").tocsr()
        return cls(kind=meta["kind"], **kwargs)


def recommendations_frame(
    recommender: Recommender, books: pd.DataFrame, user_ids: np.ndarray, k: int
) -> pd.DataFrame:
    items, scores, known = recommender.recommend(user_ids, k)
    n_users, n_recs = items.shape
    frame = pd.DataFrame(
        {
            "user_id": np.repeat(np.asarray(user_ids, dtype=np.int64), n_recs),
            "rank": np.tile(np.arange(1, n_recs + 1, dtype=np.int64), n_users),
            "book_id": items.ravel(),
            "score": scores.ravel().astype(np.float64),
            "cold_start": np.repeat(~known, n_recs),
        }
    )
    frame = frame.join(books[["title", "authors"]], on="book_id")
    return frame[["user_id", "rank", "book_id", "title", "authors", "score", "cold_start"]]


class RecommenderModel(PythonModel):
    def load_context(self, context):
        self.recommender = Recommender.load(Path(context.artifacts["recommender"]))
        self.books = pd.read_csv(context.artifacts["books"], index_col="book_id")

    def predict(
        self, context, model_input: pd.DataFrame, params: dict | None = None
    ) -> pd.DataFrame:
        k = int((params or {}).get("k", DEFAULT_K))
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
        user_ids = model_input["user_id"].to_numpy(dtype=np.int64)
        return recommendations_frame(self.recommender, self.books, user_ids, k)


mlflow.models.set_model(RecommenderModel())

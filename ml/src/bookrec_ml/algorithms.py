import numpy as np
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from bookrec_ml.config import RunConfig
from bookrec_ml.serving import Recommender

PRUNE_CHUNK = 1024


def popularity_scores(history: sp.csr_matrix) -> np.ndarray:
    return np.asarray((history > 0).sum(axis=0)).ravel().astype(np.float32)


def prune(weights: np.ndarray | sp.csr_matrix, neighbors: int) -> sp.csr_matrix:
    n_rows, n_cols = weights.shape
    neighbors = min(neighbors, n_cols)
    rows, cols, values = [], [], []
    for start in range(0, n_rows, PRUNE_CHUNK):
        block = weights[start : start + PRUNE_CHUNK]
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        top = np.argpartition(-block, neighbors - 1, axis=1)[:, :neighbors]
        rows.append(np.repeat(np.arange(start, start + len(block)), neighbors))
        cols.append(top.ravel())
        values.append(np.take_along_axis(block, top, axis=1).ravel())
    pruned = sp.csr_matrix(
        (np.concatenate(values).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_rows, n_cols),
    )
    pruned.eliminate_zeros()
    return pruned


def fit_item_knn(history: sp.csr_matrix, neighbors: int) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(history.power(2).sum(axis=0)).ravel())
    inverse = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    normalized = (history @ sp.diags(inverse.astype(np.float32))).tocsr()
    similarity = (normalized.T @ normalized).tocsr()
    similarity.setdiag(0.0)
    return prune(similarity, neighbors)


def fit_ease(history: sp.csr_matrix, l2: float, neighbors: int) -> sp.csr_matrix:
    gram = (history.T @ history).toarray().astype(np.float32)
    gram[np.diag_indices_from(gram)] += l2
    precision = np.linalg.inv(gram)
    del gram
    weights = precision / -np.diag(precision)[np.newaxis, :]
    del precision
    weights[np.diag_indices_from(weights)] = 0.0
    return prune(weights, neighbors)


def fit_als(
    history: sp.csr_matrix,
    factors: int,
    regularization: float,
    iterations: int,
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    with threadpool_limits(1, "blas"):
        model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            alpha=alpha,
            random_state=seed,
        )
        model.fit(history, show_progress=False)
    return np.asarray(model.user_factors), np.asarray(model.item_factors)


def build_recommender(
    run: RunConfig,
    history: sp.csr_matrix,
    seen: sp.csr_matrix,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    seed: int,
) -> Recommender:
    params = run.hyperparams
    common = {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "seen": seen,
        "popularity": popularity_scores(history),
    }
    if run.model == "popularity":
        return Recommender("popularity", **common)
    if run.model == "item_knn":
        similarity = fit_item_knn(history, params["neighbors"])
        return Recommender("item_item", history=history, similarity=similarity, **common)
    if run.model == "ease":
        similarity = fit_ease(history, params["l2"], params["neighbors"])
        return Recommender("item_item", history=history, similarity=similarity, **common)
    if run.model == "als":
        user_factors, item_factors = fit_als(
            history,
            factors=params["factors"],
            regularization=params["regularization"],
            iterations=params["iterations"],
            alpha=params["alpha"],
            seed=seed,
        )
        return Recommender(
            "factors", user_factors=user_factors, item_factors=item_factors, **common
        )
    raise ValueError(f"Unknown model: {run.model}")

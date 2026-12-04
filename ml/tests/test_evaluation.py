import math

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bookrec_ml.algorithms import fit_ease, fit_item_knn, prune
from bookrec_ml.evaluation import evaluate


def test_metrics_on_known_ranking(recommender):
    relevant = pd.DataFrame({"user_id": [1, 1, 2], "book_id": [20, 10, 10]})
    activity = pd.Series({1: 6, 2: 30})
    result = evaluate(recommender, relevant, activity, k=2)
    first = result.per_user.iloc[0]
    second = result.per_user.iloc[1]
    assert result.recommendations.tolist() == [[30, 20], [40, 30]]
    assert first["hits"] == 1 and second["hits"] == 0
    assert first["ndcg"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert first["recall"] == pytest.approx(0.5)
    assert result.metrics["hit_rate_at_2"] == pytest.approx(0.5)
    assert result.metrics["coverage_at_2"] == pytest.approx(0.75)
    assert result.metrics["ndcg_at_2_users_5_9"] == pytest.approx(first["ndcg"])
    assert result.metrics["ndcg_at_2_users_25_49"] == 0


def test_prune_keeps_strongest_neighbors():
    weights = np.array([[0.0, 3.0, 1.0, 2.0], [4.0, 0.0, 5.0, 1.0]], dtype=np.float32)
    pruned = prune(weights, neighbors=2).toarray()
    assert pruned.tolist() == [[0.0, 3.0, 0.0, 2.0], [4.0, 0.0, 5.0, 0.0]]


def test_item_based_models_have_empty_diagonal():
    history = sp.random(50, 20, density=0.3, format="csr", dtype=np.float32, random_state=0)
    history.data[:] = 1.0
    for similarity in (fit_item_knn(history, 5), fit_ease(history, 10.0, 5)):
        assert similarity.shape == (20, 20)
        assert np.all(similarity.diagonal() == 0)
        assert np.all(np.diff(similarity.indptr) <= 5)

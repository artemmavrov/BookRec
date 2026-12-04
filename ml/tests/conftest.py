import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bookrec_ml.serving import Recommender


@pytest.fixture
def books() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "book_id": [10, 20, 30, 40],
            "title": ["A", "B", "C", "D"],
            "authors": ["a", "b", "c", "d"],
        }
    ).set_index("book_id")


@pytest.fixture
def recommender() -> Recommender:
    seen = sp.csr_matrix(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32))
    user_factors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    item_factors = np.array([[5.0, 0.0], [1.0, 3.0], [2.0, 1.0], [0.0, 2.0]], dtype=np.float32)
    return Recommender(
        "factors",
        user_ids=np.array([1, 2]),
        item_ids=np.array([10, 20, 30, 40]),
        seen=seen,
        popularity=np.array([1.0, 4.0, 3.0, 2.0]),
        user_factors=user_factors,
        item_factors=item_factors,
    )

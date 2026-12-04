import mlflow
import numpy as np
import pandas as pd

from bookrec_ml.serving import Recommender, recommendations_frame
from bookrec_ml.train import SERVING_CODE, SIGNATURE


def test_known_user_gets_unseen_items_by_score(recommender):
    items, scores, known = recommender.recommend(np.array([1]), k=3)
    assert known.tolist() == [True]
    assert items.tolist() == [[30, 20, 40]]
    assert np.all(np.diff(scores[0]) <= 0)


def test_unknown_user_falls_back_to_popularity(recommender):
    items, _, known = recommender.recommend(np.array([999]), k=2)
    assert known.tolist() == [False]
    assert items.tolist() == [[20, 30]]


def test_k_is_capped_by_catalog_size(recommender):
    items, _, _ = recommender.recommend(np.array([999]), k=100)
    assert items.shape == (1, 4)


def test_save_and_load_roundtrip(recommender, tmp_path):
    recommender.save(tmp_path / "model")
    loaded = Recommender.load(tmp_path / "model")
    users = np.array([1, 2, 999])
    assert np.array_equal(loaded.recommend(users, 3)[0], recommender.recommend(users, 3)[0])


def test_recommendations_frame_columns(recommender, books):
    frame = recommendations_frame(recommender, books, np.array([1, 999]), k=2)
    assert frame.columns.tolist() == [
        "user_id",
        "rank",
        "book_id",
        "title",
        "authors",
        "score",
        "cold_start",
    ]
    assert frame["rank"].tolist() == [1, 2, 1, 2]
    assert frame["cold_start"].tolist() == [False, False, True, True]
    assert frame["title"].tolist()[:2] == ["C", "B"]


def test_pyfunc_model_from_code(recommender, books, tmp_path):
    recommender.save(tmp_path / "recommender")
    books.reset_index().to_csv(tmp_path / "books.csv", index=False)
    mlflow.pyfunc.save_model(
        path=tmp_path / "model",
        python_model=str(SERVING_CODE),
        artifacts={
            "recommender": str(tmp_path / "recommender"),
            "books": str(tmp_path / "books.csv"),
        },
        signature=SIGNATURE,
    )
    model = mlflow.pyfunc.load_model(str(tmp_path / "model"))
    frame = model.predict(pd.DataFrame({"user_id": [1]}), params={"k": 2})
    assert frame["book_id"].tolist() == [30, 20]

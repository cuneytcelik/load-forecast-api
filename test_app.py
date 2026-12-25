import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from data import make_load
from model import add_features


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_features_do_not_use_recent_load():
    df = make_load(days=20)
    changed = df.copy()
    changed.loc[changed.index[-23:], "load_mw"] = 0
    pd.testing.assert_series_equal(
        add_features(df)["load_lag_24"], add_features(changed)["load_lag_24"]
    )


def test_model_beats_the_baseline(client):
    m = client.get("/metrics").json()
    assert m["test_hours"] == 28 * 24
    assert m["model_mape"] < m["baseline_mape"]


def test_forecast_starts_after_the_history(client):
    body = client.post("/forecast", json={"temperatures": [5.0] * 24}).json()
    assert len(body) == 24
    assert body[0]["ts"] == "2026-01-01T00:00:00"
    assert all(50 < h["load_mw"] < 200 for h in body)


@pytest.mark.parametrize("temperatures", [[], [5.0] * 25, [500.0], ["warm"]])
def test_bad_input_is_rejected(client, temperatures):
    assert client.post("/forecast", json={"temperatures": temperatures}).status_code == 422

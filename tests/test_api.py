"""API tests (FastAPI TestClient) on tiny synthetic model bundles."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.conftest import make_engines

from turbofan_pdm.api import create_app


@pytest.fixture(scope="module")
def client(models_dir: Path) -> TestClient:
    return TestClient(create_app(models_dir))


def _payload(subset: str, n_cycles: int = 40, **extra) -> dict:
    eng = make_engines(n_units=1, n_cycles=n_cycles, seed=11).drop(
        columns=["unit_id", "rul", "rul_raw"]
    )
    return {"subset": subset, "cycles": eng.to_dict(orient="records"), **extra}


def test_health_lists_available_models(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["available_subsets"] == ["FD001", "FD003"]
    assert body["best_models"]["FD001"]["model"] == "ridge"
    assert body["best_models"]["FD003"]["model"] == "gru_rnn"


def test_health_degraded_without_models(tmp_path: Path) -> None:
    body = TestClient(create_app(tmp_path)).get("/health").json()
    assert body["status"] == "degraded"
    assert body["available_subsets"] == []


@pytest.mark.parametrize(("subset", "model"), [("FD001", "ridge"), ("FD003", "gru_rnn")])
def test_predict_returns_rul_and_risk_flag(client: TestClient, subset: str, model: str) -> None:
    resp = client.post("/predict", json=_payload(subset, unit_id=7))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == model
    assert body["unit_id"] == 7
    assert body["n_cycles"] == 40
    assert body["last_cycle"] == 40
    assert body["rul_cycles"] >= 0.0
    risk = body["risk_30_cycles"]
    assert risk["horizon_cycles"] == 30
    if subset == "FD001":  # has a P3 classifier bundle
        assert risk["source"] == "p3_classifier"
        assert risk["model"] == "logistic_regression"
        assert 0.0 <= risk["score"] <= 1.0
        assert risk["at_risk"] == (risk["score"] >= 0.3)
    else:  # no bundle: documented RUL-threshold fallback
        assert risk["source"] == "rul_threshold_fallback"
        assert risk["model"] == "rul_threshold"
        assert risk["score"] is None
        assert risk["at_risk"] == (body["rul_cycles"] <= 30)
    assert body["warning"] is None


def test_risk_flag_follows_classifier_not_rul_rule(client: TestClient) -> None:
    """Early in life the classifier says safe; late in life (low RUL) it says at risk."""
    early = client.post("/predict", json=_payload("FD001", n_cycles=15)).json()["risk_30_cycles"]
    late = client.post("/predict", json=_payload("FD001", n_cycles=60)).json()["risk_30_cycles"]
    assert late["score"] > early["score"]
    assert late["at_risk"] and not early["at_risk"]


def test_predict_is_order_independent(client: TestClient) -> None:
    p = _payload("FD001")
    a = client.post("/predict", json=p).json()
    p["cycles"] = list(reversed(p["cycles"]))
    b = client.post("/predict", json=p).json()
    assert a["rul_cycles"] == b["rul_cycles"]


def test_short_history_warns(client: TestClient) -> None:
    body = client.post("/predict", json=_payload("FD003", n_cycles=5)).json()
    assert body["warning"] and "Fewer than 30" in body["warning"]


def test_unknown_subset_rejected(client: TestClient) -> None:
    assert client.post("/predict", json=_payload("FD009")).status_code == 422


def test_model_missing_for_subset_is_503(client: TestClient) -> None:
    resp = client.post("/predict", json=_payload("FD002"))
    assert resp.status_code == 503


def test_empty_cycles_rejected(client: TestClient) -> None:
    assert client.post("/predict", json={"subset": "FD001", "cycles": []}).status_code == 422


def test_missing_sensor_rejected(client: TestClient) -> None:
    p = _payload("FD001")
    del p["cycles"][0]["sensor_7"]
    assert client.post("/predict", json=p).status_code == 422


def test_extra_field_rejected(client: TestClient) -> None:
    p = _payload("FD001")
    p["cycles"][0]["sensor_99"] = 1.0
    assert client.post("/predict", json=p).status_code == 422


def test_duplicate_cycles_rejected(client: TestClient) -> None:
    p = _payload("FD001")
    p["cycles"][1]["cycle"] = p["cycles"][0]["cycle"]
    assert client.post("/predict", json=p).status_code == 422


def test_non_finite_value_rejected(client: TestClient) -> None:
    p = _payload("FD001")
    p["cycles"][0]["sensor_2"] = "NaN"
    assert client.post("/predict", json=p).status_code == 422


def test_bad_cycle_number_rejected(client: TestClient) -> None:
    p = _payload("FD001")
    p["cycles"][0]["cycle"] = 0
    assert client.post("/predict", json=p).status_code == 422


@pytest.mark.slow
def test_real_models_match_p2_quality() -> None:
    """If real data+models exist, FD001 last-cycle predictions have RMSE in the P2 ballpark."""
    import numpy as np

    from turbofan_pdm.data.loader import get_test_last_cycles, load_subset

    models, raw = Path("models"), Path("data/raw")
    if (
        not (models / "FD001" / "best_model_cv.json").exists()
        or not (raw / "RUL_FD001.txt").exists()
    ):
        pytest.skip("real models/data not available")
    _, test_df, rul = load_subset(raw, "FD001")
    c = TestClient(create_app(models))
    truth = get_test_last_cycles(test_df, rul)
    errs = []
    for uid in range(1, 21):
        eng = test_df[test_df.unit_id == uid].drop(columns=["unit_id"])
        r = c.post("/predict", json={"subset": "FD001", "cycles": eng.to_dict(orient="records")})
        assert r.status_code == 200
        errs.append(r.json()["rul_cycles"] - float(truth.loc[truth.unit_id == uid, "rul"].iloc[0]))
    assert float(np.sqrt(np.mean(np.square(errs)))) < 25.0

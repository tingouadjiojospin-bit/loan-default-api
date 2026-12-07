from app.schemas import EXAMPLE

LOW_RISK = {"age": 50, "ed": 4, "employ": 25, "address": 20, "income": 150, "debtinc": 3.0, "creddebt": 0.5, "othdebt": 2.0}
HIGH_RISK = {"age": 24, "ed": 1, "employ": 0, "address": 1, "income": 20, "debtinc": 30.0, "creddebt": 4.0, "othdebt": 3.0}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model"] in {"logistic_regression", "random_forest"}
    assert 0.5 < info["test_metrics"]["roc_auc"] <= 1


def test_predict_valid_customer(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}


def test_high_risk_profile_scores_higher(client):
    low = client.post("/predict", json=LOW_RISK).json()["default_probability"]
    high = client.post("/predict", json=HIGH_RISK).json()["default_probability"]
    assert high > low


def test_batch_returns_one_prediction_per_customer(client):
    r = client.post("/predict/batch", json={"customers": [EXAMPLE, LOW_RISK, HIGH_RISK]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 3


def test_invalid_education_is_rejected(client):
    assert client.post("/predict", json={**EXAMPLE, "ed": 7}).status_code == 422


def test_missing_field_is_rejected(client):
    bad = {k: v for k, v in EXAMPLE.items() if k != "income"}
    assert client.post("/predict", json=bad).status_code == 422


def test_employment_longer_than_age_is_rejected(client):
    assert client.post("/predict", json={**EXAMPLE, "employ": 40}).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422

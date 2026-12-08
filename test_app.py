import random
import pytest
from app import create_app, sigmoid, train, predict


def make(n=120, seed=1):
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        t, s, k = rnd.uniform(1, 60), rnd.uniform(10, 100), rnd.randint(0, 8)
        p = 1 / (1 + 2.718 ** (-(0.6 * k - 0.07 * t - 0.5)))
        rows.append({"tenure_months": t, "monthly_spend": s, "support_tickets": k, "churned": int(rnd.random() < p)})
    return rows


@pytest.fixture()
def c(tmp_path):
    return create_app(str(tmp_path / "t.db")).test_client()


def test_health(c):
    assert c.get("/api/health").get_json()["status"] == "ok"


def test_sigmoid_bounds():
    assert sigmoid(0) == 0.5 and sigmoid(1000) < 1.0001 and sigmoid(-1000) >= 0


def test_train_and_accuracy(c):
    r = c.post("/api/train", json=make())
    assert r.status_code == 201 and r.get_json()["train_accuracy"] > 0.7


def test_score_before_train(c):
    assert c.post("/api/score", json={"tenure_months": 1, "monthly_spend": 1, "support_tickets": 1}).status_code == 409


def test_score_direction(c):
    c.post("/api/train", json=make())
    hi = c.post("/api/score", json={"tenure_months": 2, "monthly_spend": 50, "support_tickets": 8}).get_json()
    lo = c.post("/api/score", json={"tenure_months": 58, "monthly_spend": 50, "support_tickets": 0}).get_json()
    assert hi["churn_probability"] > lo["churn_probability"]
    assert hi["risk"] in ("medium", "high") and lo["risk"] == "low"


def test_model_weights_sign(c):
    c.post("/api/train", json=make())
    w = c.get("/api/model").get_json()["weights"]
    assert w["support_tickets"] > 0 and w["tenure_months"] < 0


def test_validation(c):
    assert c.post("/api/train", json=[]).status_code == 400
    bad = make(12)
    bad[0]["churned"] = 5
    assert c.post("/api/train", json=bad).status_code == 400
    same = make(12)
    for r in same:
        r["churned"] = 0
    assert c.post("/api/train", json=same).status_code == 400
    c.post("/api/train", json=make())
    assert c.post("/api/score", json={"tenure_months": -1, "monthly_spend": 1, "support_tickets": 1}).status_code == 400


def test_model_404_when_empty(c):
    assert c.get("/api/model").status_code == 404

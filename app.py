"""ChurnLens API: tiny churn-prediction service (Flask + SQLite, pure Python).

Train a logistic regression (gradient descent, standardized features) on labelled
customers, store the model in SQLite, then score new customers and see feature
weights and training metrics. Synthetic data only. AI-assisted practice project.
"""
import json
import math
import os
import sqlite3
from flask import Flask, g, jsonify, request

FEATURES = ["tenure_months", "monthly_spend", "support_tickets"]


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def train(rows, epochs=400, lr=0.3):
    n = len(rows)
    mu = [sum(r[0][j] for r in rows) / n for j in range(len(FEATURES))]
    sd = [(sum((r[0][j] - mu[j]) ** 2 for r in rows) / n) ** 0.5 or 1.0 for j in range(len(FEATURES))]
    w, b = [0.0] * len(FEATURES), 0.0
    for _ in range(epochs):
        gw, gb = [0.0] * len(FEATURES), 0.0
        for x, y in rows:
            z = b + sum(w[j] * (x[j] - mu[j]) / sd[j] for j in range(len(FEATURES)))
            e = sigmoid(z) - y
            for j in range(len(FEATURES)):
                gw[j] += e * (x[j] - mu[j]) / sd[j]
            gb += e
        w = [w[j] - lr * gw[j] / n for j in range(len(FEATURES))]
        b -= lr * gb / n
    return {"w": w, "b": b, "mu": mu, "sd": sd}


def predict(model, x):
    z = model["b"] + sum(model["w"][j] * (x[j] - model["mu"][j]) / model["sd"][j] for j in range(len(FEATURES)))
    return sigmoid(z)


def create_app(db_path=None):
    app = Flask(__name__)
    app.config["DB_PATH"] = db_path or os.environ.get("CHURNLENS_DB", "/tmp/churnlens.db")

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.row_factory = sqlite3.Row
            g.db.execute("CREATE TABLE IF NOT EXISTS models(id INTEGER PRIMARY KEY, body TEXT NOT NULL, accuracy REAL, n INTEGER)")
        return g.db

    @app.teardown_appcontext
    def close(_e):
        c = g.pop("db", None)
        if c is not None:
            c.close()

    def err(m, code=400):
        return jsonify({"error": m}), code

    def vec(d):
        try:
            v = [float(d[f]) for f in FEATURES]
        except (KeyError, TypeError, ValueError):
            return None
        return v if all(math.isfinite(a) and a >= 0 for a in v) else None

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "service": "churnlens-api"})

    @app.post("/api/train")
    def train_route():
        rows = request.get_json(silent=True)
        if not isinstance(rows, list) or len(rows) < 10 or len(rows) > 2000:
            return err("send a JSON list of 10-2000 labelled customers")
        data = []
        for i, r in enumerate(rows):
            v = vec(r) if isinstance(r, dict) else None
            if v is None or r.get("churned") not in (0, 1, True, False):
                return err(f"row {i}: need {', '.join(FEATURES)} (numbers >= 0) and churned 0/1")
            data.append((v, int(r["churned"])))
        if len({y for _, y in data}) < 2:
            return err("need both churned and retained examples")
        model = train(data)
        acc = sum((predict(model, x) >= 0.5) == bool(y) for x, y in data) / len(data)
        cur = db().execute("INSERT INTO models(body,accuracy,n) VALUES (?,?,?)", (json.dumps(model), acc, len(data)))
        db().commit()
        return jsonify({"model_id": cur.lastrowid, "train_accuracy": round(acc, 3), "n": len(data)}), 201

    def latest():
        r = db().execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()
        return (r, json.loads(r["body"])) if r else (None, None)

    @app.post("/api/score")
    def score():
        row, model = latest()
        if not row:
            return err("no model trained yet", 409)
        d = request.get_json(silent=True)
        v = vec(d) if isinstance(d, dict) else None
        if v is None:
            return err(f"need {', '.join(FEATURES)} as numbers >= 0")
        p = predict(model, v)
        return jsonify({"churn_probability": round(p, 4), "risk": "high" if p >= 0.7 else "medium" if p >= 0.4 else "low",
                        "model_id": row["id"]})

    @app.get("/api/model")
    def model_info():
        row, model = latest()
        if not row:
            return err("no model trained yet", 404)
        return jsonify({"model_id": row["id"], "train_accuracy": round(row["accuracy"], 3), "n": row["n"],
                        "weights": {f: round(w, 3) for f, w in zip(FEATURES, model["w"])}})

    return app


app = create_app()

if __name__ == "__main__":
    app.run()

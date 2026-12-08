# ChurnLens API

Tiny churn-prediction service: Flask + SQLite, logistic regression written in pure Python (standardized features, gradient descent). Train on labelled customers, score new ones, inspect weights and training accuracy.

Built as a practice project for a data science internship application. AI-assisted, synthetic data only, not a production model (no train/test split in the API, training accuracy only).

Endpoints: `GET /api/health`, `POST /api/train`, `POST /api/score`, `GET /api/model`.

Run: `pip install flask pytest && python -m pytest -q && python app.py`

On the free Vercel deploy the SQLite file is in `/tmp`, so the stored model resets when the instance recycles.

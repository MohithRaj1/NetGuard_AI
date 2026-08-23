# NetGuard-AI — Explainable Real-Time Network Intrusion Detection

An ML-based network intrusion detection system trained on the real NSL-KDD
dataset, with SHAP explainability and a live-streaming dashboard.

## What's inside

- `data/` — the real NSL-KDD train/test sets (KDDTrain+.txt, KDDTest+.txt)
- `ml/` — training pipeline: preprocessing, baseline model, XGBoost model,
  Random Forest comparison model, SHAP explainer, evaluation
- `backend/` — FastAPI app serving predictions + SHAP explanations over
  REST and a WebSocket that replays real held-out test traffic as a live
  simulated feed
- `frontend/` — single-page dashboard (vanilla JS + Chart.js): live feed
  table, rolling traffic-composition chart, click-through SHAP explanation
  panel

## How to run it

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (run once — saves artifacts to `backend/artifacts/`)
```bash
cd ml
python train.py
```
This trains on 125,973 real NSL-KDD records and evaluates on 22,544 held-out
records. It prints precision/recall/F1 per attack class (dos, normal, probe,
r2l, u2r) plus a confusion matrix, and saves everything the backend needs:
the trained XGBoost model, the fitted SHAP explainer, the scaler/encoders,
and a slice of real test rows used to simulate "live traffic".

### 3. Start the backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Open the dashboard
Visit `http://localhost:8000` — the backend serves the frontend directly.
Click "Start stream" to begin replaying real test traffic through the
model in real time. Click any row in the live feed to see the SHAP
explanation for that specific classification.

## Why the numbers look the way they do

Macro-F1 lands around 0.56, and recall on the `r2l` class is very low
(~8%). This is not a bug — it is a well-known, honest property of NSL-KDD:
`r2l` and `u2r` attacks are extremely rare in the training data (995 and 52
rows respectively, vs 67,343 normal rows), so the model has very little
signal to learn them from. This is worth discussing directly if asked about
it: accuracy alone (78%) looks fine, but macro-F1 and per-class recall
expose the real weak points — the kind of nuance that distinguishes an
evaluation that actually checked class-level performance from one that
only reports headline accuracy.

## Extending it

- Swap in CICIDS2017 for a more modern dataset (same `ml/columns.py` +
  `ml/train.py` structure applies with updated column names)
- Add SMOTE oversampling on `r2l`/`u2r` before training to see if recall
  improves and at what precision cost
- Port `frontend/index.html` to a React app — the state model (feed array,
  rolling chart data, selected-row SHAP panel) maps directly to
  `useState`/`useEffect` hooks if you want to match your other projects'
  stack

## Suggested resume bullet

> **NetGuard-AI — Explainable Network Intrusion Detection System** |
> Python, XGBoost, SHAP, FastAPI, WebSockets, Chart.js
> - Trained and evaluated an XGBoost classifier on the NSL-KDD dataset
>   (125K+ records) across 5 traffic categories, using macro-F1 and
>   per-class recall to expose class-imbalance weaknesses hidden by
>   accuracy alone.
> - Built a SHAP-based explainability layer surfacing per-prediction
>   feature attributions, served via FastAPI and rendered as an
>   interactive panel in a live dashboard.
> - Implemented a WebSocket pipeline streaming real-time traffic
>   classifications with a rolling composition chart and clickable
>   per-event explanations.

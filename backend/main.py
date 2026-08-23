"""
NetGuard-AI backend.

- GET  /api/metadata       -> model metrics, class names, dataset stats
- WS   /ws/stream          -> replays real (held-out) NSL-KDD test rows as
                              "live traffic", pushing a classification +
                              SHAP explanation for each one
- POST /ws control messages: {"action": "start"} / {"action": "stop"} /
                              {"action": "speed", "ms": 400}
"""
import asyncio
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ARTIFACT_DIR = Path(__file__).parent / "artifacts"

app = FastAPI(title="NetGuard-AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load trained artifacts once at startup ----
model = joblib.load(ARTIFACT_DIR / "model.joblib")
label_encoder = joblib.load(ARTIFACT_DIR / "label_encoder.joblib")
try:
    explainer = joblib.load(ARTIFACT_DIR / "explainer.joblib")
except (TypeError, ValueError):
    explainer = shap.TreeExplainer(model)
metadata = json.loads((ARTIFACT_DIR / "metadata.json").read_text())
sim_traffic = pd.read_csv(ARTIFACT_DIR / "sim_traffic.csv")
sim_labels: List[str] = json.loads((ARTIFACT_DIR / "sim_labels.json").read_text())

FEATURE_NAMES = metadata["feature_names"]
CLASS_NAMES = metadata["class_names"]

# The raw feature names are one-hot/verbose; group the top SHAP drivers back
# into human-readable base features for the dashboard's explanation panel.
def humanize_feature(name: str) -> str:
    for base in ["protocol_type", "service", "flag"]:
        if name.startswith(base + "_"):
            return f"{base} = {name[len(base) + 1:]}"
    return name


def explain_row(row_values: np.ndarray, predicted_idx: int, top_n: int = 5) -> List[Dict]:
    """Return the top_n features pushing this prediction toward its predicted class."""
    shap_vals = explainer.shap_values(row_values.reshape(1, -1))
    # xgboost multiclass TreeExplainer -> shap_vals shape (1, n_features, n_classes)
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        class_shap = arr[0, :, predicted_idx]
    else:  # binary / older shap versions -> list per class
        class_shap = np.asarray(shap_vals[predicted_idx])[0]

    order = np.argsort(-np.abs(class_shap))[:top_n]
    return [
        {
            "feature": humanize_feature(FEATURE_NAMES[i]),
            "impact": round(float(class_shap[i]), 4),
            "direction": "toward" if class_shap[i] > 0 else "away",
        }
        for i in order
    ]


def classify_row(idx: int) -> Dict:
    row = sim_traffic.iloc[idx].values.astype(float)
    proba = model.predict_proba(row.reshape(1, -1))[0]
    pred_idx = int(np.argmax(proba))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(proba[pred_idx])
    explanation = explain_row(row, pred_idx)
    return {
        "row_index": idx,
        "predicted_class": pred_class,
        "true_class": sim_labels[idx],
        "confidence": round(confidence, 4),
        "correct": pred_class == sim_labels[idx],
        "explanation": explanation,
    }


@app.get("/api/metadata")
def get_metadata():
    return {
        "class_names": CLASS_NAMES,
        "metrics": metadata["metrics"],
        "trained_rows": metadata["trained_rows"],
        "tested_rows": metadata["tested_rows"],
        "sim_rows_available": len(sim_traffic),
    }


@app.get("/api/classify/{row_index}")
def classify_single(row_index: int):
    row_index = row_index % len(sim_traffic)
    return classify_row(row_index)


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    running = False
    interval_ms = 700
    idx = 0

    async def send_next():
        nonlocal idx
        result = classify_row(idx % len(sim_traffic))
        await ws.send_json({"type": "event", "data": result})
        idx += 1

    try:
        while True:
            try:
                # Non-blocking check for control messages
                msg = await asyncio.wait_for(ws.receive_text(), timeout=interval_ms / 1000)
                payload = json.loads(msg)
                if payload.get("action") == "start":
                    running = True
                elif payload.get("action") == "stop":
                    running = False
                elif payload.get("action") == "speed":
                    interval_ms = max(150, int(payload.get("ms", 700)))
            except asyncio.TimeoutError:
                if running:
                    await send_next()
    except WebSocketDisconnect:
        pass


# Serve the built frontend (index.html + assets) if present
frontend_dist = Path(__file__).parent.parent / "frontend"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

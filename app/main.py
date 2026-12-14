"""FastAPI service for the Zomato Order Intelligence capstone."""
from __future__ import annotations
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import json, time
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from app.support_assistant import answer as support_answer
from src.features import build_features
from mlops.monitoring import metrics

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "zomato-order-intelligence-1.0"
ETA = CANCEL = None
THRESHOLD = 0.10
ETA_CONFIDENCE_PROXY = 1.0 / (1.0 + 4.9098)  # inverse-error proxy from held-out RMSE; not a calibrated probability

class PredictionRequest(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: str
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float | None = None
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)

class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ETA, CANCEL, THRESHOLD
    ETA = joblib.load(ROOT / "models/eta_pipeline.joblib")
    CANCEL = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    THRESHOLD = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
    yield

app = FastAPI(title="Zomato Order Intelligence API", version=MODEL_VERSION, lifespan=lifespan)

@app.middleware("http")
async def count_http_errors(request, call_next):
    response = await call_next(request)
    if response.status_code >= 400:
        metrics.record_error()
    return response

def _frame(payload: dict) -> pd.DataFrame:
    # Preserve the same raw feature columns used by Part B; saved pipeline owns build_features and frozen counts.
    return pd.DataFrame([payload])

def _log(endpoint: str, prediction: float | int | str, confidence: float, latency_ms: float):
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": MODEL_VERSION,
           "endpoint": endpoint, "prediction": prediction, "confidence": float(confidence),
           "latency_ms": round(float(latency_ms), 3)}
    path = ROOT / "logs/predictions.jsonl"; path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
    metrics.record(endpoint, latency_ms, error=False, prediction=prediction)

@app.get("/")
def root(): return {"message": "Welcome to the Zomato Order Intelligence API"}

@app.get("/health")
def health(): return {"status": "ok"}

@app.get("/info")
def info():
    return {"model_version": MODEL_VERSION, "eta_model": type(ETA.named_steps['model']).__name__ if ETA else "not_loaded",
            "cancel_model": type(CANCEL.named_steps['model']).__name__ if CANCEL else "not_loaded",
            "threshold": THRESHOLD, "features": {"numeric": ["items","order_value_inr","distance_km","prep_time_min","rider_load","promo_used"],
            "categorical": ["city","weather","payment_mode","restaurant_id","order_ts"]}}

@app.post("/predict/eta")
def predict_eta(req: PredictionRequest):
    if ETA is None: raise HTTPException(503, "Models are not loaded")
    t=time.perf_counter(); x=_frame(req.model_dump()); pred=float(ETA.predict(x)[0]); latency=(time.perf_counter()-t)*1000
    _log("/predict/eta", pred, ETA_CONFIDENCE_PROXY, latency)
    return {"eta_minutes": pred, "model_version": MODEL_VERSION}

@app.post("/predict/cancel-risk")
def predict_cancel(req: PredictionRequest):
    if CANCEL is None: raise HTTPException(503, "Models are not loaded")
    t=time.perf_counter(); x=_frame(req.model_dump()); p=float(CANCEL.predict_proba(x)[0,1]); flag=bool(p>=THRESHOLD); latency=(time.perf_counter()-t)*1000
    _log("/predict/cancel-risk", p, max(p,1-p), latency)
    return {"cancel_probability": p, "flag": flag, "threshold": THRESHOLD, "model_version": MODEL_VERSION}

@app.post("/support/ask")
def ask_support(req: SupportRequest):
    result=support_answer(req.question)
    return {"answer":result["answer"], "refused":result["refused"], "sources":result.get("sources",[]),
            "guardrails":{"input":result.get("input_guard",{}),"similarity_reason":result.get("reason"),"similarity":result.get("similarity")}}

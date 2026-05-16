# backend/main.py

import time
from typing import List, Dict, Any
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conint, confloat, constr
import pickle
import pandas as pd

from health import (
    MODEL_PATH,
    run_lightweight_checks,
    run_detailed_checks,
    determine_lightweight_status,
    determine_detailed_status,
    get_uptime,
    check_model_meta
)

app = FastAPI(title="Customer Churn Prediction API")

SERVICE_START_TIME = time.time()

model = None
model_load_error = None
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    model_load_error = str(e)
    print("Error loading the model:", e)

# --- Define Input Schema ---
class CustomerInput(BaseModel):
    tenure:        conint(ge=0)
    monthly_charges: confloat(ge=0.0)
    contract:      constr(strict=True)
    gender:        constr(strict=True)
    senior_citizen: conint(ge=0, le=1)
    partner:       constr(strict=True)
    dependents:    constr(strict=True)

    internet_service:  constr(strict=True)
    paperless_billing: constr(strict=True)
    payment_method:    constr(strict=True)

    # ONE field instead of seven: a list of service names
    services_list:    List[constr(strict=True)] = []

def make_feature_df(data: CustomerInput) -> pd.DataFrame:
    d = data.dict()

    # 1) Derive total_charges & avg_charge_per_month
    d['total_charges'] = d['tenure'] * d['monthly_charges']
    d['avg_charge_per_month'] = d['total_charges'] / (d['tenure'] + 1e-6)

    # 2) Tenure bucket
    t = d['tenure']
    if t <= 12:
        d['tenure_bucket'] = '0-12'
    elif t <= 24:
        d['tenure_bucket'] = '12-24'
    elif t <= 48:
        d['tenure_bucket'] = '24-48'
    else:
        d['tenure_bucket'] = '48+'

    # 3) Reconstruct the 7 service flags from services_list
    svc_map = {
        "Multiple Lines":     "multiple_lines",
        "Online Security":    "online_security",
        "Online Backup":      "online_backup",
        "Device Protection":  "device_protection",
        "Tech Support":       "tech_support",
        "Streaming TV":       "streaming_tv",
        "Streaming Movies":   "streaming_movies",
    }
    # initialize all to "No"
    for col in svc_map.values():
        d[col] = "No"
    # mark selected as "Yes"
    for svc in d.pop('services_list', []):
        key = svc_map.get(svc)
        if key:
            d[key] = "Yes"

    # 4) Compute services_count if your pipeline uses it
    d['services_count'] = sum(1 for col in svc_map.values() if d[col] == "Yes")

    # 5) Build DataFrame with exact column order your pipeline expects
    cols = [
        'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
        'services_count', 'contract', 'gender', 'senior_citizen', 'partner',
        'dependents', 'internet_service', 'paperless_billing', 'payment_method',
        # the 7 flags:
        'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'tenure_bucket'
    ]
    return pd.DataFrame([d], columns=cols)

# --- Prediction Endpoint ---
@app.post("/predict")
async def predict_churn(data: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = make_feature_df(data)
        proba = model.predict_proba(df)[0, 1]
        threshold = 0.5  # or your tuned threshold
        prediction = "Yes" if proba >= threshold else "No"
        return {"prediction": prediction, "probability": proba}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


# ============== Health Check Endpoints ==============

class HealthResponse(BaseModel):
    status: str
    service: str
    uptime_seconds: float
    uptime: str
    started_at: str
    checks: Dict[str, Any]


class HealthDetailsResponse(BaseModel):
    status: str
    service: str
    version: str
    uptime_seconds: float
    uptime: str
    started_at: str
    timestamp: str
    checks: Dict[str, Any]


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """
    轻量级健康检查 - 供部署平台判断服务是否可接流量。
    只检查 API 进程存活和模型是否可用，不依赖数据库。
    """
    checks = run_lightweight_checks(model)
    return {
        "status": determine_lightweight_status(checks),
        "service": "churn-prediction-api",
        "uptime_seconds": round(time.time() - SERVICE_START_TIME, 2),
        "uptime": get_uptime(SERVICE_START_TIME),
        "started_at": datetime.fromtimestamp(SERVICE_START_TIME, tz=timezone.utc).isoformat(),
        "checks": checks
    }


@app.get("/health/details", response_model=HealthDetailsResponse, tags=["health"])
async def health_details():
    """
    详细诊断 - 供开发排障用。
    包含模型、数据库、训练产物、配置四块。
    数据库不可用时标记为 degraded，不影响整体服务可用性判断。
    """
    checks = run_detailed_checks(model, model_load_error)
    meta_info = check_model_meta()

    version = meta_info.get("version", "unknown")
    version_str = str(version) if version is not None else "unknown"

    return {
        "status": determine_detailed_status(checks),
        "service": "churn-prediction-api",
        "version": version_str,
        "uptime_seconds": round(time.time() - SERVICE_START_TIME, 2),
        "uptime": get_uptime(SERVICE_START_TIME),
        "started_at": datetime.fromtimestamp(SERVICE_START_TIME, tz=timezone.utc).isoformat(),
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "checks": checks
    }

# backend/main.py

import os
import sys
import io
import traceback
from typing import List
from contextlib import redirect_stdout

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, conint, confloat, constr
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_artifacts import (
    load_active_artifacts,
    migrate_legacy_if_needed,
    run_training_pipeline,
    ACTIVE_MODEL_DIR
)

app = FastAPI(title="Customer Churn Prediction API")

migrate_legacy_if_needed()
model, manifest, threshold = load_active_artifacts()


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
    services_list:    List[constr(strict=True)] = []


def make_feature_df(data: CustomerInput) -> pd.DataFrame:
    d = data.dict()

    d['total_charges'] = d['tenure'] * d['monthly_charges']
    d['avg_charge_per_month'] = d['total_charges'] / (d['tenure'] + 1e-6)

    t = d['tenure']
    if t <= 12:
        d['tenure_bucket'] = '0-12'
    elif t <= 24:
        d['tenure_bucket'] = '12-24'
    elif t <= 48:
        d['tenure_bucket'] = '24-48'
    else:
        d['tenure_bucket'] = '48+'

    svc_map = {
        "Multiple Lines":     "multiple_lines",
        "Online Security":    "online_security",
        "Online Backup":      "online_backup",
        "Device Protection":  "device_protection",
        "Tech Support":       "tech_support",
        "Streaming TV":       "streaming_tv",
        "Streaming Movies":   "streaming_movies",
    }
    for col in svc_map.values():
        d[col] = "No"
    for svc in d.pop('services_list', []):
        key = svc_map.get(svc)
        if key:
            d[key] = "Yes"

    d['services_count'] = sum(1 for col in svc_map.values() if d[col] == "Yes")

    cols = [
        'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
        'services_count', 'contract', 'gender', 'senior_citizen', 'partner',
        'dependents', 'internet_service', 'paperless_billing', 'payment_method',
        'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'tenure_bucket'
    ]
    return pd.DataFrame([d], columns=cols)


@app.post("/predict")
async def predict_churn(data: CustomerInput):
    global model, threshold
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = make_feature_df(data)
        proba = model.predict_proba(df)[0, 1]
        prediction = "Yes" if proba >= threshold else "No"
        return {"prediction": prediction, "probability": float(proba)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.get("/model-info")
async def model_info():
    if manifest is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return manifest


@app.post("/retrain")
async def retrain_model(file: UploadFile = File(...)):
    global model, manifest, threshold
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        required_cols = [
            'tenure', 'monthly_charges', 'total_charges', 'contract', 'gender',
            'senior_citizen', 'partner', 'dependents', 'internet_service',
            'multiple_lines', 'online_security', 'online_backup',
            'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
            'paperless_billing', 'payment_method', 'churn'
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {', '.join(missing)}"
            )

        os.makedirs(ACTIVE_MODEL_DIR, exist_ok=True)

        logs_capture = io.StringIO()
        with redirect_stdout(logs_capture):
            new_manifest = run_training_pipeline(df)

        model, manifest, threshold = load_active_artifacts()

        return {
            "status": "success",
            "model_id": new_manifest["model_id"],
            "accuracy": new_manifest["metrics"]["accuracy"],
            "classification_report": new_manifest["classification_report_summary"]
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")


@app.get("/health")
async def health():
    return {"status": "ok"}

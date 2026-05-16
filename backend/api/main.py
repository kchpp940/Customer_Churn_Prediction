import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, conint, confloat, constr
import pandas as pd

from features import (
    build_training_data,
    build_prediction_data,
    validate_training_columns
)
from model_service import get_model_service
from trainer import train_model

app = FastAPI(title="Customer Churn Prediction API")

model_service = get_model_service()

MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')
META_PATH = os.getenv('META_PATH', 'model_meta.json')


class CustomerInput(BaseModel):
    tenure: conint(ge=0)
    monthly_charges: confloat(ge=0.0)
    contract: constr(strict=True)
    gender: constr(strict=True)
    senior_citizen: conint(ge=0, le=1)
    partner: constr(strict=True)
    dependents: constr(strict=True)
    internet_service: constr(strict=True)
    paperless_billing: constr(strict=True)
    payment_method: constr(strict=True)
    services_list: List[constr(strict=True)] = []


def save_model_artifacts(model_bytes: bytes, meta: Dict[str, Any]) -> None:
    tmp_model = MODEL_PATH + '.tmp'
    tmp_meta = META_PATH + '.tmp'

    with open(tmp_model, 'wb') as f:
        f.write(model_bytes)

    with open(tmp_meta, 'w') as f:
        json.dump(meta, f, indent=2, default=str)

    os.replace(tmp_model, MODEL_PATH)
    os.replace(tmp_meta, META_PATH)


@app.post("/predict")
async def predict_churn(data: CustomerInput):
    if not model_service.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = build_prediction_data(data.dict())
        proba = model_service.predict_proba(df)
        threshold = model_service.get_threshold()
        prediction = "Yes" if proba >= threshold else "No"
        return {
            "prediction": prediction,
            "probability": proba,
            "threshold": threshold
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/retrain")
async def retrain_model(file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")

    try:
        df = pd.read_csv(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

    missing_cols = validate_training_columns(df)
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing_cols)}"
        )

    try:
        training_df = build_training_data(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data preprocessing failed: {str(e)}")

    try:
        result = train_model(training_df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

    try:
        metrics = result['metrics']
        meta = {
            "metrics": metrics,
            "threshold": float(metrics.get('threshold', 0.5)),
            "updated_at": datetime.utcnow().isoformat() + "Z",
            "version": int(time.time())
        }

        save_model_artifacts(result['model_bytes'], meta)

        model_service.reload()

        return {
            "status": "success",
            "message": "Model retrained and deployed successfully",
            "data": {
                "model_version": meta["version"],
                "updated_at": meta["updated_at"],
                "metrics": metrics
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to deploy model: {str(e)}")


@app.get("/model/info")
async def get_model_info():
    meta = model_service.get_meta()
    return {
        "loaded": model_service.is_loaded(),
        "threshold": model_service.get_threshold(),
        "meta": meta
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model_service.is_loaded()
    }

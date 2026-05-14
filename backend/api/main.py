# backend/main.py

import os
import threading
import pickle
import pandas as pd
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conint, confloat, constr

app = FastAPI(title="Customer Churn Prediction API")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(BASE_DIR, 'model.pkl')

model_lock = threading.Lock()
model = None
model_last_modified: Optional[float] = None

def load_model():
    global model, model_last_modified
    
    with model_lock:
        if not os.path.exists(MODEL_FILE):
            model = None
            model_last_modified = None
            raise HTTPException(
                status_code=503,
                detail=f"Model file not found: {MODEL_FILE}"
            )
        
        try:
            current_mtime = os.path.getmtime(MODEL_FILE)
            
            if model_last_modified is not None and current_mtime <= model_last_modified:
                return
            
            with open(MODEL_FILE, 'rb') as f:
                loaded_model = pickle.load(f)
            
            model = loaded_model
            model_last_modified = current_mtime
            
        except pickle.UnpicklingError as e:
            model = None
            model_last_modified = None
            raise HTTPException(
                status_code=503,
                detail=f"Invalid model format: {str(e)}"
            )
        except Exception as e:
            model = None
            model_last_modified = None
            raise HTTPException(
                status_code=503,
                detail=f"Failed to load model: {str(e)}"
            )

@app.on_event("startup")
async def startup_event():
    try:
        load_model()
        print(f"✅ Model loaded successfully from {MODEL_FILE}")
    except HTTPException as e:
        print(f"⚠️ {e.detail}")
        print("   The /predict endpoint will return errors until a valid model is trained.")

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
    load_model()
    
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable at {MODEL_FILE}"
        )

    try:
        df = make_feature_df(data)
        proba = model.predict_proba(df)[0, 1]
        threshold = 0.5
        prediction = "Yes" if proba >= threshold else "No"
        return {
            "prediction": prediction,
            "probability": float(proba)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

@app.get("/health")
async def health():
    return {"status": "ok"}

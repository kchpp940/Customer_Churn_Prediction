# backend/main.py

from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conint, confloat
import pickle
import pandas as pd

from feature_engineering import engineer_prediction_record

app = FastAPI(title="Customer Churn Prediction API")

# --- Load the Trained Model ---
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    model = None
    print("Error loading the model:", e)

# --- Define Input Schema ---
class CustomerInput(BaseModel):
    tenure:             conint(ge=0)
    monthly_charges:    confloat(ge=0.0)
    contract:           str
    gender:             str
    senior_citizen:     conint(ge=0, le=1)
    partner:            str
    dependents:         str

    internet_service:   str
    paperless_billing:  str
    payment_method:     str

    services_list:      List[str] = []

def make_feature_df(data: CustomerInput) -> pd.DataFrame:
    return engineer_prediction_record(data.dict())

# --- Prediction Endpoint ---
@app.post("/predict")
async def predict_churn(data: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = make_feature_df(data)
        proba = model.predict_proba(df)[0, 1]
        threshold = 0.5
        prediction = "Yes" if proba >= threshold else "No"
        return {"prediction": prediction, "probability": proba}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

# --- Health Check ---
@app.get("/health")
async def health():
    return {"status": "ok"}

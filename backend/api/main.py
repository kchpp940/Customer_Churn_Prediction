# backend/main.py

from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, conint, confloat, constr
import pickle
import pandas as pd
import io

app = FastAPI(title="Customer Churn Prediction API")

try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    model = None
    print("Error loading the model:", e)

THRESHOLD = 0.5
HIGH_RISK_THRESHOLD = 0.7

REQUIRED_COLUMNS = [
    'tenure', 'monthly_charges', 'contract', 'gender', 'senior_citizen',
    'partner', 'dependents', 'internet_service', 'paperless_billing',
    'payment_method'
]

SERVICE_COLUMNS = [
    'multiple_lines', 'online_security', 'online_backup',
    'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies'
]

SERVICE_NAME_MAP = {
    "Multiple Lines":     "multiple_lines",
    "Online Security":    "online_security",
    "Online Backup":      "online_backup",
    "Device Protection":  "device_protection",
    "Tech Support":       "tech_support",
    "Streaming TV":       "streaming_tv",
    "Streaming Movies":   "streaming_movies",
}

COLUMN_ALIASES = {
    'customerid': 'customer_id',
    'seniorcitizen': 'senior_citizen',
    'phoneservice': 'phone_service',
    'multiplelines': 'multiple_lines',
    'internetservice': 'internet_service',
    'onlinesecurity': 'online_security',
    'onlinebackup': 'online_backup',
    'deviceprotection': 'device_protection',
    'techsupport': 'tech_support',
    'streamingtv': 'streaming_tv',
    'streamingmovies': 'streaming_movies',
    'paperlessbilling': 'paperless_billing',
    'monthlycharges': 'monthly_charges',
    'totalcharges': 'total_charges',
    'paymentmethod': 'payment_method',
    'churn': 'churn',
    'partner': 'partner',
    'dependents': 'dependents',
    'contract': 'contract',
    'tenure': 'tenure',
    'gender': 'gender',
}

VALID_CONTRACT = ["Month-to-month", "One year", "Two year"]
VALID_GENDER = ["Female", "Male"]
VALID_YES_NO = ["Yes", "No"]
VALID_INTERNET = ["DSL", "Fiber optic", "No"]
VALID_PAYMENT = [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
]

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

class SingleInputDict(BaseModel):
    tenure: int
    monthly_charges: float
    contract: str
    gender: str
    senior_citizen: int
    partner: str
    dependents: str
    internet_service: str
    paperless_billing: str
    payment_method: str
    multiple_lines: Optional[str] = "No"
    online_security: Optional[str] = "No"
    online_backup: Optional[str] = "No"
    device_protection: Optional[str] = "No"
    tech_support: Optional[str] = "No"
    streaming_tv: Optional[str] = "No"
    streaming_movies: Optional[str] = "No"

def _services_list_to_flags(services_list: List[str]) -> Dict[str, str]:
    flags = {col: "No" for col in SERVICE_COLUMNS}
    for svc in services_list:
        key = SERVICE_NAME_MAP.get(svc)
        if key:
            flags[key] = "Yes"
    return flags

def _build_features_row(row: Dict[str, Any]) -> Dict[str, Any]:
    d = {}

    d['tenure'] = int(row['tenure'])
    d['monthly_charges'] = float(row['monthly_charges'])
    d['contract'] = str(row['contract']).strip()
    d['gender'] = str(row['gender']).strip()
    d['senior_citizen'] = int(row['senior_citizen'])
    d['partner'] = str(row['partner']).strip()
    d['dependents'] = str(row['dependents']).strip()
    d['internet_service'] = str(row['internet_service']).strip()
    d['paperless_billing'] = str(row['paperless_billing']).strip()
    d['payment_method'] = str(row['payment_method']).strip()

    for col in SERVICE_COLUMNS:
        val = row.get(col, "No")
        d[col] = "Yes" if str(val).strip().lower() == "yes" else "No"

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

    d['services_count'] = sum(
        1 for col in SERVICE_COLUMNS if d[col] == "Yes"
    )

    cols = [
        'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
        'services_count', 'contract', 'gender', 'senior_citizen', 'partner',
        'dependents', 'internet_service', 'paperless_billing', 'payment_method',
        'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'tenure_bucket'
    ]
    return {col: d[col] for col in cols}

def make_feature_df_from_input(data: CustomerInput) -> pd.DataFrame:
    base = data.dict()
    services_list = base.pop('services_list', [])
    flags = _services_list_to_flags(services_list)
    base.update(flags)
    feature_row = _build_features_row(base)
    return pd.DataFrame([feature_row])

def _normalize_csv_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    rename_map = {}
    for col in df.columns:
        if col in COLUMN_ALIASES and col != COLUMN_ALIASES[col]:
            rename_map[col] = COLUMN_ALIASES[col]
    if rename_map:
        df = df.rename(columns=rename_map)
    return df

def _validate_enum(
    df: pd.DataFrame,
    col: str,
    valid_values: List[str],
    field_name: str
) -> Optional[Dict[str, Any]]:
    if col not in df.columns:
        return None
    col_values = df[col].astype(str).str.strip()
    invalid_mask = ~col_values.isin(valid_values)
    invalid_indices = df.index[invalid_mask].tolist()
    if invalid_indices:
        rows = [str(i + 2) for i in invalid_indices]
        return {
            "field": field_name,
            "csv_column": col,
            "valid_values": valid_values,
            "invalid_rows": rows[:10]
        }
    return None

def validate_csv(df: pd.DataFrame) -> Dict[str, Any]:
    normalized = _normalize_csv_columns(df.copy())
    errors = []

    actual_cols = set(normalized.columns.tolist())
    missing = set(REQUIRED_COLUMNS) - actual_cols
    if missing:
        errors.append({
            "type": "missing_fields",
            "fields": sorted(list(missing))
        })

    if 'senior_citizen' in normalized.columns:
        invalid_rows = []
        for idx, val in enumerate(normalized['senior_citizen'].tolist()):
            try:
                num_val = int(str(val).strip())
                if num_val not in [0, 1]:
                    invalid_rows.append(str(idx + 2))
            except Exception:
                invalid_rows.append(str(idx + 2))
        if invalid_rows:
            errors.append({
                "type": "invalid_field_value",
                "field": "senior_citizen",
                "csv_column": "senior_citizen",
                "valid_values": [0, 1],
                "invalid_rows": invalid_rows[:10]
            })

    if 'tenure' in normalized.columns:
        invalid_rows = []
        for idx, val in enumerate(normalized['tenure'].tolist()):
            try:
                num_val = float(str(val).strip())
                if num_val < 0 or int(num_val) != num_val:
                    invalid_rows.append(str(idx + 2))
            except Exception:
                invalid_rows.append(str(idx + 2))
        if invalid_rows:
            errors.append({
                "type": "invalid_field_value",
                "field": "tenure",
                "csv_column": "tenure",
                "valid_values": ["non-negative integers"],
                "invalid_rows": invalid_rows[:10]
            })

    if 'monthly_charges' in normalized.columns:
        invalid_rows = []
        for idx, val in enumerate(normalized['monthly_charges'].tolist()):
            try:
                num_val = float(str(val).strip())
                if num_val < 0:
                    invalid_rows.append(str(idx + 2))
            except Exception:
                invalid_rows.append(str(idx + 2))
        if invalid_rows:
            errors.append({
                "type": "invalid_field_value",
                "field": "monthly_charges",
                "csv_column": "monthly_charges",
                "valid_values": ["non-negative numbers"],
                "invalid_rows": invalid_rows[:10]
            })

    enum_checks = [
        ('contract', VALID_CONTRACT, 'contract'),
        ('gender', VALID_GENDER, 'gender'),
        ('internet_service', VALID_INTERNET, 'internet_service'),
        ('payment_method', VALID_PAYMENT, 'payment_method'),
    ]
    for col, valid_vals, field_name in enum_checks:
        err = _validate_enum(normalized, col, valid_vals, field_name)
        if err:
            err["type"] = "invalid_field_value"
            errors.append(err)

    for col in ['partner', 'dependents', 'paperless_billing']:
        err = _validate_enum(normalized, col, VALID_YES_NO, col)
        if err:
            err["type"] = "invalid_field_value"
            errors.append(err)

    for col in SERVICE_COLUMNS:
        if col in normalized.columns:
            err = _validate_enum(normalized, col, VALID_YES_NO, col)
            if err:
                err["type"] = "invalid_field_value"
                errors.append(err)

    return {"ok": len(errors) == 0, "errors": errors, "normalized_df": normalized}

def make_batch_feature_df(normalized_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in normalized_df.iterrows():
        row_dict = row.to_dict()
        feature_row = _build_features_row(row_dict)
        rows.append(feature_row)
    return pd.DataFrame(rows)

@app.post("/predict")
async def predict_churn(data: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = make_feature_df_from_input(data)
        proba = model.predict_proba(df)[0, 1]
        prediction = "Yes" if proba >= THRESHOLD else "No"
        high_risk = bool(proba >= HIGH_RISK_THRESHOLD)
        return {
            "prediction": prediction,
            "probability": proba,
            "high_risk": high_risk
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not file.filename.lower().endswith('.csv'):
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "errors": [{
                    "type": "file_format_error",
                    "message": "请上传 CSV 格式文件"
                }]
            }
        )

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "errors": [{
                    "type": "file_parse_error",
                    "message": f"无法解析 CSV 文件: {str(e)}"
                }]
            }
        )

    if df.empty:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "errors": [{
                    "type": "empty_file",
                    "message": "CSV 文件为空"
                }]
            }
        )

    validation = validate_csv(df)
    if not validation["ok"]:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "errors": validation["errors"]
            }
        )

    try:
        feature_df = make_batch_feature_df(validation["normalized_df"])
        probas = model.predict_proba(feature_df)[:, 1]

        predictions = []
        for idx, proba in enumerate(probas):
            prediction = "Yes" if proba >= THRESHOLD else "No"
            high_risk = bool(proba >= HIGH_RISK_THRESHOLD)
            predictions.append({
                "row_index": idx + 2,
                "probability": float(proba),
                "prediction": prediction,
                "high_risk": high_risk
            })

        return {
            "ok": True,
            "total_records": len(predictions),
            "high_risk_count": sum(1 for p in predictions if p["high_risk"]),
            "predictions": predictions
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "errors": [{
                    "type": "prediction_error",
                    "message": f"批量预测错误: {e}"
                }]
            }
        )

@app.get("/health")
async def health():
    return {"status": "ok"}

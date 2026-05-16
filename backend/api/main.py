import os
import pickle
from typing import List, Optional
from fastapi import FastAPI, status, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, conint, confloat, constr
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from common.logging_config import setup_logger, get_extra
from common.errors import ErrorCode, get_error_info


def create_http_exception(
    error_code: str,
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    details: Optional[str] = None
) -> HTTPException:
    error_info = get_error_info(error_code)
    detail = {
        "error_code": error_code,
        "message": error_info["message"],
        "suggestion": error_info["suggestion"],
    }
    if details:
        detail["details"] = details
    return HTTPException(status_code=status_code, detail=detail)

logger = setup_logger("churn_api")

app = FastAPI(title="Customer Churn Prediction API")

model = None

STAGE_MODEL_LOAD = "model_load"
STAGE_PREDICT = "predict"


def load_model(model_path: str = 'model.pkl'):
    global model
    logger.info("正在加载模型", extra=get_extra(STAGE_MODEL_LOAD, path=model_path))

    if not os.path.exists(model_path):
        error_info = get_error_info(ErrorCode.MODEL_NOT_FOUND)
        logger.warning(
            f"模型文件不存在: {model_path}",
            extra=get_extra(
                STAGE_MODEL_LOAD,
                ErrorCode.MODEL_NOT_FOUND,
                error_info["suggestion"],
                path=model_path
            )
        )
        model = None
        return

    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        logger.info(
            "模型加载成功",
            extra=get_extra(STAGE_MODEL_LOAD, path=model_path)
        )
    except Exception as e:
        error_info = get_error_info(ErrorCode.MODEL_LOAD_ERROR)
        logger.error(
            f"模型加载失败: {str(e)}",
            extra=get_extra(
                STAGE_MODEL_LOAD,
                ErrorCode.MODEL_LOAD_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        model = None


load_model()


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
        "Multiple Lines": "multiple_lines",
        "Online Security": "online_security",
        "Online Backup": "online_backup",
        "Device Protection": "device_protection",
        "Tech Support": "tech_support",
        "Streaming TV": "streaming_tv",
        "Streaming Movies": "streaming_movies",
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


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        f"未处理的异常: {str(exc)}",
        extra=get_extra(
            "unhandled_exception",
            ErrorCode.API_INTERNAL_ERROR,
            get_error_info(ErrorCode.API_INTERNAL_ERROR)["suggestion"],
            path=request.url.path,
            method=request.method,
            error_details=str(exc)
        )
    )
    error_info = get_error_info(ErrorCode.API_INTERNAL_ERROR)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": ErrorCode.API_INTERNAL_ERROR,
            "message": error_info["message"],
            "suggestion": error_info["suggestion"]
        }
    )


@app.post("/predict")
async def predict_churn(data: CustomerInput):
    global model

    logger.info(
        "收到预测请求",
        extra=get_extra(
            STAGE_PREDICT,
            tenure=data.tenure,
            monthly_charges=data.monthly_charges,
            contract=data.contract
        )
    )

    if model is None:
        logger.warning(
            "预测失败：模型未加载",
            extra=get_extra(
                STAGE_PREDICT,
                ErrorCode.MODEL_NOT_FOUND,
                get_error_info(ErrorCode.MODEL_NOT_FOUND)["suggestion"]
            )
        )
        raise create_http_exception(
            ErrorCode.MODEL_NOT_FOUND,
            status.HTTP_503_SERVICE_UNAVAILABLE
        )

    try:
        df = make_feature_df(data)
        proba = model.predict_proba(df)[0, 1]
        threshold = 0.5
        prediction = "Yes" if proba >= threshold else "No"

        logger.info(
            f"预测成功: {prediction}, 概率: {proba:.4f}",
            extra=get_extra(
                STAGE_PREDICT,
                prediction=prediction,
                probability=float(proba)
            )
        )

        return {"prediction": prediction, "probability": proba}

    except Exception as e:
        logger.error(
            f"预测失败: {str(e)}",
            extra=get_extra(
                STAGE_PREDICT,
                ErrorCode.MODEL_PREDICTION_ERROR,
                get_error_info(ErrorCode.MODEL_PREDICTION_ERROR)["suggestion"],
                error_details=str(e)
            )
        )
        raise create_http_exception(
            ErrorCode.MODEL_PREDICTION_ERROR,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=str(e)
        )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }

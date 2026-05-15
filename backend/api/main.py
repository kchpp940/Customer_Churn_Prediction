# backend/main.py

from typing import List, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conint, confloat, constr
import pickle
import pandas as pd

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

# --- Explanation Logic ---
def generate_explanations(data: CustomerInput, churn_prob: float, feature_df: pd.DataFrame) -> List[Dict]:
    d = data.dict()

    svc_map = {
        "Multiple Lines":     "multiple_lines",
        "Online Security":    "online_security",
        "Online Backup":      "online_backup",
        "Device Protection":  "device_protection",
        "Tech Support":       "tech_support",
        "Streaming TV":       "streaming_tv",
        "Streaming Movies":   "streaming_movies",
    }
    services_flags = {v: "No" for v in svc_map.values()}
    for svc in d.get('services_list', []):
        key = svc_map.get(svc)
        if key:
            services_flags[key] = "Yes"
    services_count = sum(1 for v in services_flags.values() if v == "Yes")

    risk_attributes = []
    protect_attributes = []

    if d['contract'] == 'Month-to-month':
        risk_attributes.append('月付合同')
    elif d['contract'] in ['One year', 'Two year']:
        protect_attributes.append(f"{d['contract']} 合同")

    if d['tenure'] <= 12:
        risk_attributes.append(f"短 tenure ({d['tenure']} 个月)")
    elif d['tenure'] >= 48:
        protect_attributes.append(f"长 tenure ({d['tenure']} 个月)")

    if d['monthly_charges'] >= 60:
        risk_attributes.append(f"高月费 (${d['monthly_charges']:.0f})")
    elif d['monthly_charges'] <= 30:
        protect_attributes.append(f"低月费 (${d['monthly_charges']:.0f})")

    if d['payment_method'] == 'Electronic check':
        risk_attributes.append('电子支票支付')
    elif 'automatic' in d['payment_method'].lower():
        protect_attributes.append('自动支付')

    if d['internet_service'] == 'Fiber optic':
        risk_attributes.append('光纤网络')
    elif d['internet_service'] == 'DSL':
        protect_attributes.append('DSL 网络')

    if services_count == 0:
        risk_attributes.append('无附加服务')
    elif services_count <= 2:
        risk_attributes.append(f"仅 {services_count} 项附加服务")
    elif services_count >= 4:
        protect_attributes.append(f"{services_count} 项附加服务")

    if services_flags['tech_support'] == 'No' and d['internet_service'] != 'No':
        risk_attributes.append('无技术支持')
    elif services_flags['tech_support'] == 'Yes':
        protect_attributes.append('有技术支持')

    if services_flags['online_security'] == 'No' and d['internet_service'] != 'No':
        risk_attributes.append('无在线安全')
    elif services_flags['online_security'] == 'Yes':
        protect_attributes.append('有在线安全')

    if d['paperless_billing'] == 'Yes' and d['payment_method'] == 'Electronic check':
        risk_attributes.append('无纸化账单+电子支票')

    if d['senior_citizen'] == 1:
        risk_attributes.append('老年用户')

    explanations = []

    if churn_prob >= 0.5:
        if len(risk_attributes) >= 3:
            explanations.append({
                'factor': '高风险组合特征',
                'value': ', '.join(risk_attributes[:3]),
                'impact': 'increase_risk',
                'explanation': f"{'、'.join(risk_attributes[:3])} 同时出现，这是典型的高 churn 风险客户画像"
            })
        elif risk_attributes:
            explanations.append({
                'factor': '主要风险因素',
                'value': ', '.join(risk_attributes),
                'impact': 'increase_risk',
                'explanation': f"{'、'.join(risk_attributes)} 是推高本次 churn 概率的主要原因"
            })

        if len(risk_attributes) > 3:
            explanations.append({
                'factor': '其他风险因素',
                'value': ', '.join(risk_attributes[3:5]),
                'impact': 'increase_risk',
                'explanation': f"此外{'、'.join(risk_attributes[3:5])} 也对 churn 预测有正向贡献"
            })

        if protect_attributes:
            explanations.append({
                'factor': '保护性因素',
                'value': ', '.join(protect_attributes[:2]),
                'impact': 'decrease_risk',
                'explanation': f"{'、'.join(protect_attributes[:2])} 起到了一定的风险抵消作用"
            })
    else:
        if len(protect_attributes) >= 3:
            explanations.append({
                'factor': '稳定组合特征',
                'value': ', '.join(protect_attributes[:3]),
                'impact': 'decrease_risk',
                'explanation': f"{'、'.join(protect_attributes[:3])} 同时出现，这是典型的低 churn 风险客户画像"
            })
        elif protect_attributes:
            explanations.append({
                'factor': '主要稳定因素',
                'value': ', '.join(protect_attributes),
                'impact': 'decrease_risk',
                'explanation': f"{'、'.join(protect_attributes)} 是拉低本次 churn 概率的主要原因"
            })

        if len(protect_attributes) > 3:
            explanations.append({
                'factor': '其他稳定因素',
                'value': ', '.join(protect_attributes[3:5]),
                'impact': 'decrease_risk',
                'explanation': f"此外{'、'.join(protect_attributes[3:5])} 也对降低 churn 风险有帮助"
            })

        if risk_attributes:
            explanations.append({
                'factor': '潜在风险点',
                'value': ', '.join(risk_attributes[:2]),
                'impact': 'increase_risk',
                'explanation': f"需要关注{'、'.join(risk_attributes[:2])} 这些可能引发 churn 的潜在因素"
            })

    return explanations[:3]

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
        explanations = generate_explanations(data, proba, df)
        return {"prediction": prediction, "probability": float(proba), "explanations": explanations}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

# --- Health Check ---
@app.get("/health")
async def health():
    return {"status": "ok"}

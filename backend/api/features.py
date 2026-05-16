import pandas as pd
import numpy as np

COLUMN_NAME_MAP = {
    'customerID': 'customer_id',
    'gender': 'gender',
    'SeniorCitizen': 'senior_citizen',
    'Partner': 'partner',
    'Dependents': 'dependents',
    'tenure': 'tenure',
    'PhoneService': 'phone_service',
    'MultipleLines': 'multiple_lines',
    'InternetService': 'internet_service',
    'OnlineSecurity': 'online_security',
    'OnlineBackup': 'online_backup',
    'DeviceProtection': 'device_protection',
    'TechSupport': 'tech_support',
    'StreamingTV': 'streaming_tv',
    'StreamingMovies': 'streaming_movies',
    'Contract': 'contract',
    'PaperlessBilling': 'paperless_billing',
    'PaymentMethod': 'payment_method',
    'MonthlyCharges': 'monthly_charges',
    'TotalCharges': 'total_charges',
    'Churn': 'churn'
}

SERVICE_FIELD_MAP = {
    "Multiple Lines": "multiple_lines",
    "Online Security": "online_security",
    "Online Backup": "online_backup",
    "Device Protection": "device_protection",
    "Tech Support": "tech_support",
    "Streaming TV": "streaming_tv",
    "Streaming Movies": "streaming_movies",
}

REQUIRED_COLUMNS = [
    'tenure', 'monthly_charges', 'total_charges', 'churn',
    'contract', 'gender', 'senior_citizen', 'partner', 'dependents',
    'internet_service', 'multiple_lines', 'online_security', 'online_backup',
    'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
    'paperless_billing', 'payment_method'
]

FEATURE_COLUMNS = [
    'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
    'services_count', 'contract', 'gender', 'senior_citizen', 'partner',
    'dependents', 'internet_service', 'paperless_billing', 'payment_method',
    'multiple_lines', 'online_security', 'online_backup',
    'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
    'tenure_bucket'
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.rename(columns={k: v for k, v in COLUMN_NAME_MAP.items() if k in df.columns})
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if 'churn' in df.columns:
        df['churn'] = df['churn'].astype(str).str.lower().map({'yes': 1, 'no': 0})

    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    df['avg_charge_per_month'] = df['total_charges'] / (df['tenure'] + 1e-3)

    svc_cols = list(SERVICE_FIELD_MAP.values())
    df['services_count'] = df[svc_cols].apply(
        lambda row: sum(str(x).lower() == 'yes' for x in row),
        axis=1
    )

    df['tenure_bucket'] = pd.cut(
        df['tenure'],
        bins=[-1, 12, 24, 48, np.inf],
        labels=['0-12', '12-24', '24-48', '48+']
    )

    return df


def build_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)

    base_cols = [
        'tenure', 'monthly_charges', 'total_charges',
        'contract', 'gender', 'senior_citizen', 'partner', 'dependents',
        'internet_service', 'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'paperless_billing', 'payment_method'
    ]

    if 'churn' in df.columns:
        df = df[base_cols + ['churn']].dropna()
    else:
        df = df[base_cols].dropna()

    df = engineer_features(df)

    return df


def build_prediction_data(input_dict: dict) -> pd.DataFrame:
    d = dict(input_dict)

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

    for col in SERVICE_FIELD_MAP.values():
        d[col] = "No"
    for svc in d.pop('services_list', []):
        key = SERVICE_FIELD_MAP.get(svc)
        if key:
            d[key] = "Yes"

    d['services_count'] = sum(1 for col in SERVICE_FIELD_MAP.values() if d[col] == "Yes")

    return pd.DataFrame([d], columns=FEATURE_COLUMNS)


def validate_training_columns(df: pd.DataFrame) -> list:
    normalized_cols = set(normalize_columns(df).columns)
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized_cols]
    return missing

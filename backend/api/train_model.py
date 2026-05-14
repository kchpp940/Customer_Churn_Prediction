import os
import io
import pickle
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model.pkl')

REQUIRED_COLUMNS = [
    'tenure', 'MonthlyCharges', 'Contract', 'gender', 'SeniorCitizen',
    'Partner', 'Dependents', 'InternetService', 'PaperlessBilling',
    'PaymentMethod', 'Churn'
]

SERVICE_COLUMNS = [
    'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
]


def validate_columns(df: pd.DataFrame):
    df.columns = df.columns.str.strip()
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def preprocess_for_training(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()

    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df = df.dropna(subset=['TotalCharges'])

    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)

    df['total_charges'] = df['tenure'] * df['MonthlyCharges']
    df['avg_charge_per_month'] = df['total_charges'] / (df['tenure'] + 1e-6)

    def get_tenure_bucket(t):
        if t <= 12:
            return '0-12'
        elif t <= 24:
            return '12-24'
        elif t <= 48:
            return '24-48'
        else:
            return '48+'

    df['tenure_bucket'] = df['tenure'].apply(get_tenure_bucket)

    for col in SERVICE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: 'Yes' if x == 'Yes' else 'No')
        else:
            df[col] = 'No'

    df['services_count'] = sum(
        (df[col] == 'Yes').astype(int) for col in SERVICE_COLUMNS
    )

    df = df.rename(columns={
        'MonthlyCharges': 'monthly_charges',
        'Contract': 'contract',
        'SeniorCitizen': 'senior_citizen',
        'Partner': 'partner',
        'Dependents': 'dependents',
        'InternetService': 'internet_service',
        'PaperlessBilling': 'paperless_billing',
        'PaymentMethod': 'payment_method',
        'MultipleLines': 'multiple_lines',
        'OnlineSecurity': 'online_security',
        'OnlineBackup': 'online_backup',
        'DeviceProtection': 'device_protection',
        'TechSupport': 'tech_support',
        'StreamingTV': 'streaming_tv',
        'StreamingMovies': 'streaming_movies',
    })

    return df


def build_feature_df_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = preprocess_for_training(df)

    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
        'services_count', 'contract', 'gender', 'senior_citizen', 'partner',
        'dependents', 'internet_service', 'paperless_billing', 'payment_method',
        'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'tenure_bucket'
    ]
    return df[feature_cols], df['Churn']


def train_pipeline(X: pd.DataFrame, y: pd.Series):
    numeric_features = [
        'tenure', 'monthly_charges', 'total_charges', 'avg_charge_per_month',
        'services_count', 'senior_citizen'
    ]
    categorical_features = list(set(X.columns) - set(numeric_features))

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(random_state=42))
    ])

    return model


def train_model_from_csv(file_bytes: bytes) -> dict:
    df = pd.read_csv(io.BytesIO(file_bytes))

    validate_columns(df)

    X, y = build_feature_df_from_raw(df)

    y = y.map({'Yes': 1, 'No': 0})
    if y.isna().any():
        raise ValueError("Invalid values in 'Churn' column. Expected 'Yes' or 'No'")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = train_pipeline(X_train, y_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['No', 'Yes'])

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)

    return {
        "accuracy": accuracy,
        "classification_report": report
    }

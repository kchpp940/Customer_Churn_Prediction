import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple


# ─── Constants ────────────────────────────────────────────────────────────────

EPSILON: float = 1e-3

# ─── Enums ────────────────────────────────────────────────────────────────────

VALID_CONTRACTS: List[str] = ["Month-to-month", "One year", "Two year"]
VALID_GENDERS: List[str] = ["Female", "Male"]
VALID_YES_NO: List[str] = ["No", "Yes"]
VALID_INTERNET_SERVICE: List[str] = ["DSL", "Fiber optic", "No"]
VALID_PAYMENT_METHODS: List[str] = [
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]

SERVICE_DISPLAY_TO_FIELD: Dict[str, str] = {
    "Multiple Lines":     "multiple_lines",
    "Online Security":    "online_security",
    "Online Backup":      "online_backup",
    "Device Protection":  "device_protection",
    "Tech Support":       "tech_support",
    "Streaming TV":       "streaming_tv",
    "Streaming Movies":   "streaming_movies",
}

SERVICE_FIELDS: List[str] = list(SERVICE_DISPLAY_TO_FIELD.values())
VALID_SERVICES: List[str] = list(SERVICE_DISPLAY_TO_FIELD.keys())

TENURE_BINS: List[float] = [-1, 12, 24, 48, np.inf]
TENURE_LABELS: List[str] = ["0-12", "12-24", "24-48", "48+"]

BASE_FEATURES: List[str] = [
    "tenure", "monthly_charges", "total_charges",
    "contract", "gender", "senior_citizen", "partner", "dependents",
    "internet_service", "multiple_lines", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
    "paperless_billing", "payment_method",
]

ENGINEERED_FEATURES: List[str] = [
    "avg_charge_per_month", "services_count", "tenure_bucket",
]

NUMERIC_FEATURES: List[str] = [
    "tenure", "monthly_charges", "total_charges",
    "avg_charge_per_month", "services_count",
]

CATEGORICAL_FEATURES: List[str] = [
    "contract", "gender", "senior_citizen", "partner", "dependents",
    "internet_service", "paperless_billing", "payment_method",
    "tenure_bucket",
]

PIPELINE_FEATURE_ORDER: List[str] = NUMERIC_FEATURES + [
    "contract", "gender", "senior_citizen", "partner", "dependents",
    "internet_service", "paperless_billing", "payment_method",
] + SERVICE_FIELDS + ["tenure_bucket"]


# ─── Validation ───────────────────────────────────────────────────────────────

def validate_categorical(field: str, value: str, valid_values: List[str]) -> None:
    if value not in valid_values:
        raise ValueError(
            f"Invalid {field}: '{value}'. Must be one of {valid_values}"
        )


def validate_prediction_input(data: Dict[str, Any]) -> None:
    validate_categorical("contract", data["contract"], VALID_CONTRACTS)
    validate_categorical("gender", data["gender"], VALID_GENDERS)
    validate_categorical("partner", data["partner"], VALID_YES_NO)
    validate_categorical("dependents", data["dependents"], VALID_YES_NO)
    validate_categorical("internet_service", data["internet_service"], VALID_INTERNET_SERVICE)
    validate_categorical("paperless_billing", data["paperless_billing"], VALID_YES_NO)
    validate_categorical("payment_method", data["payment_method"], VALID_PAYMENT_METHODS)

    for svc in data.get("services_list", []):
        if svc not in VALID_SERVICES:
            raise ValueError(
                f"Invalid service: '{svc}'. Must be one of {VALID_SERVICES}"
            )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def compute_total_charges(total_charges_raw: Any, tenure: int, monthly_charges: float) -> float:
    try:
        val = float(total_charges_raw)
        if np.isfinite(val) and val >= 0:
            return val
    except (ValueError, TypeError):
        pass
    return tenure * monthly_charges


def compute_avg_charge_per_month(total_charges: float, tenure: int) -> float:
    return total_charges / (tenure + EPSILON)


def compute_tenure_bucket(tenure: int) -> str:
    for i, upper in enumerate(TENURE_BINS[1:], start=1):
        if tenure <= upper:
            return TENURE_LABELS[i - 1]
    return TENURE_LABELS[-1]


def compute_services_count(row: Dict[str, Any]) -> int:
    return sum(1 for col in SERVICE_FIELDS if str(row.get(col, "")).lower() == "yes")


def services_list_to_flags(services_list: List[str]) -> Dict[str, str]:
    flags = {field: "No" for field in SERVICE_FIELDS}
    for svc in services_list:
        field = SERVICE_DISPLAY_TO_FIELD.get(svc)
        if field:
            flags[field] = "Yes"
    return flags


# ─── Training Path: Process a full DataFrame ─────────────────────────────────

def engineer_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["total_charges"] = df.apply(
        lambda r: compute_total_charges(r["total_charges"], r["tenure"], r["monthly_charges"]),
        axis=1,
    )

    df = df[BASE_FEATURES + ["churn"]].dropna()

    df["avg_charge_per_month"] = df.apply(
        lambda r: compute_avg_charge_per_month(r["total_charges"], r["tenure"]),
        axis=1,
    )

    df["services_count"] = df.apply(compute_services_count, axis=1)

    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    )

    return df


# ─── Prediction Path: Process a single record ────────────────────────────────

def engineer_prediction_record(data: Dict[str, Any]) -> pd.DataFrame:
    validate_prediction_input(data)

    d = dict(data)

    d["total_charges"] = compute_total_charges(
        d.get("total_charges"), d["tenure"], d["monthly_charges"]
    )
    d["avg_charge_per_month"] = compute_avg_charge_per_month(
        d["total_charges"], d["tenure"]
    )

    d["tenure_bucket"] = compute_tenure_bucket(d["tenure"])

    services_list = d.pop("services_list", [])
    flags = services_list_to_flags(services_list)
    d.update(flags)

    d["services_count"] = compute_services_count(d)

    row = {col: d.get(col) for col in PIPELINE_FEATURE_ORDER}
    return pd.DataFrame([row], columns=PIPELINE_FEATURE_ORDER)

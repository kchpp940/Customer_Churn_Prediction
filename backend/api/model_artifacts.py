# backend/api/model_artifacts.py

import os
import json
import pickle
import shutil
import time
import uuid
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from sqlalchemy import create_engine
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    RocCurveDisplay
)
import matplotlib.pyplot as plt

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR      = os.path.join(BASE_DIR, '..', 'models')
ACTIVE_MODEL_DIR = os.path.join(MODELS_DIR, 'active')
ACTIVE_MODEL_PKL = os.path.join(ACTIVE_MODEL_DIR, 'model.pkl')
ACTIVE_MANIFEST  = os.path.join(ACTIVE_MODEL_DIR, 'manifest.json')
ACTIVE_REPORTS_DIR = os.path.join(ACTIVE_MODEL_DIR, 'reports')
OLD_MODEL_PKL   = os.path.join(BASE_DIR, '..', 'model.pkl')

# ─── Database Connection ──────────────────────────────────────────────────────
DB_USER     = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST     = os.getenv('DB_HOST', 'postgres')
DB_PORT     = os.getenv('DB_PORT', '5432')
DB_NAME     = os.getenv('DB_NAME', 'churn_db')

ENGINE = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ─── Artifact I/O ─────────────────────────────────────────────────────────────
def load_active_artifacts():
    if not os.path.exists(ACTIVE_MODEL_PKL) or not os.path.exists(ACTIVE_MANIFEST):
        return None, None, 0.5
    try:
        with open(ACTIVE_MODEL_PKL, 'rb') as f:
            model = pickle.load(f)
        with open(ACTIVE_MANIFEST, 'r') as f:
            manifest = json.load(f)
        threshold = float(manifest.get('threshold', 0.5))
        return model, manifest, threshold
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return None, None, 0.5


def migrate_legacy_if_needed():
    if os.path.exists(ACTIVE_MODEL_PKL) and os.path.exists(ACTIVE_MANIFEST):
        return

    if not os.path.exists(OLD_MODEL_PKL):
        return

    try:
        os.makedirs(ACTIVE_MODEL_DIR, exist_ok=True)

        with open(OLD_MODEL_PKL, 'rb') as f:
            model = pickle.load(f)

        with open(ACTIVE_MODEL_PKL, 'wb') as f:
            pickle.dump(model, f)

        manifest = {
            "model_id": "legacy_migrated",
            "artifact_state": "legacy_migrated",
            "created_at": None,
            "training_duration_seconds": None,
            "data_size": {},
            "threshold": 0.5,
            "metrics": {},
            "classification_report_summary": {},
            "model_type": "GradientBoostingClassifier",
            "hyperparameters": {},
            "note": "Migrated from legacy model.pkl on startup"
        }

        with open(ACTIVE_MANIFEST, 'w') as f:
            json.dump(manifest, f, indent=2)

        print("✅ Legacy model.pkl migrated to models/active/")
    except Exception as e:
        print(f"⚠️  Failed to migrate legacy model: {e}")


def write_artifacts(model, manifest, reports_dir, output_dir=ACTIVE_MODEL_DIR):
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    with open(os.path.join(output_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    target_reports = os.path.join(output_dir, 'reports')
    if os.path.exists(target_reports):
        shutil.rmtree(target_reports)
    if os.path.exists(reports_dir):
        shutil.copytree(reports_dir, target_reports)

# ─── Training Pipeline ────────────────────────────────────────────────────────
def load_and_engineer(df: pd.DataFrame = None) -> pd.DataFrame:
    if df is None:
        df = pd.read_sql("SELECT * FROM customers", ENGINE)

    df['churn'] = df['churn'].astype(str).str.lower().map({'yes':1, 'no':0})
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')

    base = [
        'tenure','monthly_charges','total_charges',
        'contract','gender','senior_citizen','partner','dependents',
        'internet_service','multiple_lines','online_security','online_backup',
        'device_protection','tech_support','streaming_tv','streaming_movies',
        'paperless_billing','payment_method'
    ]
    df = df[base + ['churn']].dropna()

    df['avg_charge_per_month'] = df['total_charges'] / (df['tenure'] + 1e-3)
    svc_cols = [
        'multiple_lines','online_security','online_backup',
        'device_protection','tech_support',
        'streaming_tv','streaming_movies'
    ]
    df['services_count'] = df[svc_cols].apply(
        lambda row: sum(str(x).lower()=='yes' for x in row),
        axis=1
    )
    df['tenure_bucket'] = pd.cut(
        df['tenure'],
        bins=[-1,12,24,48,np.inf],
        labels=['0-12','12-24','24-48','48+']
    )
    return df


def build_preprocessor():
    num_feats = [
        'tenure','monthly_charges','total_charges',
        'avg_charge_per_month','services_count'
    ]
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_feats = [
        'contract','gender','senior_citizen','partner','dependents',
        'internet_service','paperless_billing','payment_method',
        'tenure_bucket'
    ]
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer([
        ('num', num_pipe, num_feats),
        ('cat', cat_pipe, cat_feats)
    ])


def train_and_tune(X_train, y_train):
    preprocessor = build_preprocessor()

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', GradientBoostingClassifier(random_state=42))
    ])

    param_dist = {
        'model__n_estimators':     [100, 200, 300, 500],
        'model__learning_rate':    [0.01, 0.03, 0.05, 0.1],
        'model__max_depth':        [3, 5, 7],
        'model__subsample':        [0.6, 0.8, 1.0],
        'model__min_samples_split':[2, 5, 10],
        'model__min_samples_leaf': [1, 3, 5]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=20,
        scoring='roc_auc',
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    search.fit(X_train, y_train)
    print("▶️ Best GBM params:", search.best_params_)
    print("▶️ Best CV ROC AUC:", search.best_score_)
    return search.best_estimator_, search.best_params_


def find_best_threshold(y_true, y_proba):
    best_thr, best_f1 = 0.5, 0
    for thr in np.linspace(0.1, 0.9, 81):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


def evaluate_and_report(model, X_test, y_test, threshold, reports_dir):
    os.makedirs(reports_dir, exist_ok=True)

    proba = model.predict_proba(X_test)[:,1]
    preds = (proba >= threshold).astype(int)

    cr = classification_report(y_test, preds, output_dict=True)
    cr_text = classification_report(y_test, preds)
    with open(os.path.join(reports_dir, 'classification_report.txt'),'w') as f:
        f.write(cr_text)

    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1]); ax.set_xticklabels(['Stay','Churn'])
    ax.set_yticks([0,1]); ax.set_yticklabels(['Stay','Churn'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for i in (0,1):
        for j in (0,1):
            ax.text(j, i, cm[i,j], ha='center', va='center')
    fig.savefig(os.path.join(reports_dir, 'confusion_matrix.png'))
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax2)
    fig2.savefig(os.path.join(reports_dir, 'roc_curve.png'))
    plt.close(fig2)

    auc = roc_auc_score(y_test, proba)
    f1v = f1_score(y_test, preds)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)

    md = f"""\
# Gradient Boosting Churn Model Report

**Test ROC AUC:** {auc:.4f}
**Test F1 (@thr={threshold:.2f}):** {f1v:.3f}
**Test Accuracy:** {acc:.4f}
**Test Precision:** {prec:.4f}
**Test Recall:** {rec:.4f}

## Classification Report
{cr_text}

![](confusion_matrix.png) ![](roc_curve.png)
"""
    with open(os.path.join(reports_dir, 'model_report.md'),'w') as f:
        f.write(md)

    metrics = {
        'roc_auc': round(auc, 4),
        'f1_score': round(f1v, 4),
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4)
    }

    cr_summary = {}
    for label in ['0', '1']:
        if label in cr:
            cr_summary[label] = {
                'precision': round(cr[label]['precision'], 4),
                'recall': round(cr[label]['recall'], 4),
                'f1_score': round(cr[label]['f1-score'], 4),
                'support': cr[label]['support']
            }

    return metrics, cr_summary


def run_training_pipeline(df: pd.DataFrame = None) -> dict:
    start_time = time.time()

    df = load_and_engineer(df)

    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("🔍 Tuning Gradient Boosting...")
    gbm_pipe, best_params = train_and_tune(X_train, y_train)

    print("🔧 Finding best classification threshold...")
    proba_test = gbm_pipe.predict_proba(X_test)[:,1]
    thr, f1v = find_best_threshold(y_test, proba_test)
    print(f"👉 Best threshold = {thr:.2f}, F1 = {f1v:.3f}")

    print("📊 Generating reports...")
    temp_reports_dir = os.path.join(MODELS_DIR, '_temp_reports')
    if os.path.exists(temp_reports_dir):
        shutil.rmtree(temp_reports_dir)
    metrics, cr_summary = evaluate_and_report(
        gbm_pipe, X_test, y_test, thr, temp_reports_dir
    )

    training_duration = round(time.time() - start_time, 2)
    model_id = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]

    manifest = {
        'model_id': model_id,
        'artifact_state': 'standard',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'training_duration_seconds': training_duration,
        'data_size': {
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'total_samples': len(df)
        },
        'threshold': round(float(thr), 4),
        'metrics': metrics,
        'classification_report_summary': cr_summary,
        'model_type': 'GradientBoostingClassifier',
        'hyperparameters': best_params
    }

    print("💾 Writing model artifacts...")
    write_artifacts(gbm_pipe, manifest, temp_reports_dir, ACTIVE_MODEL_DIR)

    shutil.rmtree(temp_reports_dir)
    print(f"✅ Done. Model {model_id} is now active.")

    return manifest

# backend/api/train_model.py

import os
import pickle
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    RocCurveDisplay
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(BASE_DIR, 'model.pkl')

DB_USER     = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST     = os.getenv('DB_HOST', 'localhost')
DB_PORT     = os.getenv('DB_PORT', '5432')
DB_NAME     = os.getenv('DB_NAME', 'churn_db')

ENGINE = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def load_and_engineer() -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM customers", ENGINE)

    df['churn'] = df['churn'].str.lower().map({'yes':1, 'no':0})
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
    return search.best_estimator_

def find_best_threshold(y_true, y_proba):
    best_thr, best_f1 = 0.5, 0
    for thr in np.linspace(0.1, 0.9, 81):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1

def evaluate_and_report(model, X_test, y_test, threshold):
    os.makedirs('reports', exist_ok=True)

    proba = model.predict_proba(X_test)[:,1]
    preds = (proba >= threshold).astype(int)

    cr = classification_report(y_test, preds)
    with open('reports/classification_report.txt','w') as f:
        f.write(cr)

    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1]); ax.set_xticklabels(['Stay','Churn'])
    ax.set_yticks([0,1]); ax.set_yticklabels(['Stay','Churn'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for i in (0,1):
        for j in (0,1):
            ax.text(j, i, cm[i,j], ha='center', va='center')
    fig.savefig('reports/confusion_matrix.png')
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax2)
    fig2.savefig('reports/roc_curve.png')
    plt.close(fig2)

    auc = roc_auc_score(y_test, proba)
    f1v = f1_score(y_test, preds)
    md = f"""\
# Gradient Boosting Churn Model Report

**Test ROC AUC:** {auc:.4f}  
**Test F1 (@thr={threshold:.2f}):** {f1v:.3f}

## Classification Report  
{cr}

scss
Copy
Edit

![](confusion_matrix.png) ![](roc_curve.png)
"""
    with open('reports/model_report.md','w') as f:
        f.write(md)

def save_model_atomic(model, model_path):
    dir_name = os.path.dirname(model_path)
    if not dir_name:
        dir_name = '.'
    fd, temp_path = tempfile.mkstemp(dir=dir_name, prefix='.model_', suffix='.pkl.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            pickle.dump(model, f)
        os.replace(temp_path, model_path)
        print(f"✅ Model saved to: {model_path}")
    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        raise e

if __name__ == '__main__':
    df = load_and_engineer()

    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("🔍 Tuning Gradient Boosting...")
    gbm_pipe = train_and_tune(X_train, y_train)

    print("🔧 Finding best classification threshold...")
    proba_test = gbm_pipe.predict_proba(X_test)[:,1]
    thr, f1v = find_best_threshold(y_test, proba_test)
    print(f"👉 Best threshold = {thr:.2f}, F1 = {f1v:.3f}")

    print("📊 Generating reports...")
    evaluate_and_report(gbm_pipe, X_test, y_test, thr)

    save_model_atomic(gbm_pipe, MODEL_FILE)
    print("✅ Done. Model and reports are saved.")

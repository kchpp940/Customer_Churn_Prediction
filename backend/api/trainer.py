import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score, accuracy_score


def build_preprocessor() -> ColumnTransformer:
    num_feats = [
        'tenure', 'monthly_charges', 'total_charges',
        'avg_charge_per_month', 'services_count'
    ]
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_feats = [
        'contract', 'gender', 'senior_citizen', 'partner', 'dependents',
        'internet_service', 'paperless_billing', 'payment_method',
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


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.1, 0.9, 81):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


def train_model(df: pd.DataFrame) -> Dict[str, Any]:
    X = df.drop('churn', axis=1)
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', GradientBoostingClassifier(random_state=42))
    ])

    param_dist = {
        'model__n_estimators': [100, 200, 300],
        'model__learning_rate': [0.03, 0.05, 0.1],
        'model__max_depth': [3, 5],
        'model__subsample': [0.8, 1.0],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=10,
        scoring='roc_auc',
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    proba_test = best_model.predict_proba(X_test)[:, 1]
    threshold, best_f1 = find_best_threshold(y_test, proba_test)
    preds_test = (proba_test >= threshold).astype(int)

    metrics = {
        'accuracy': float(accuracy_score(y_test, preds_test)),
        'roc_auc': float(roc_auc_score(y_test, proba_test)),
        'f1_score': float(best_f1),
        'threshold': float(threshold),
        'classification_report': classification_report(y_test, preds_test, output_dict=True),
        'best_params': search.best_params_,
        'train_samples': len(X_train),
        'test_samples': len(X_test)
    }

    model_bytes = pickle.dumps(best_model)

    return {
        'model_bytes': model_bytes,
        'metrics': metrics
    }

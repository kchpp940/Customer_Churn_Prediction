import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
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

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from common.logging_config import setup_logger, get_extra
from common.errors import ErrorCode, get_error_info

logger = setup_logger("model_training")

STAGE_DB_CONNECT = "db_connect"
STAGE_DATA_LOAD = "data_load"
STAGE_DATA_ENGINEER = "data_engineer"
STAGE_DATA_SPLIT = "data_split"
STAGE_MODEL_TRAIN = "model_train"
STAGE_THRESHOLD_TUNE = "threshold_tune"
STAGE_MODEL_EVALUATE = "model_evaluate"
STAGE_MODEL_SAVE = "model_save"


def get_db_engine():
    logger.info("正在连接数据库", extra=get_extra(STAGE_DB_CONNECT))

    DB_USER = os.getenv('DB_USER', 'user')
    DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
    DB_HOST = os.getenv('DB_HOST', 'postgres')
    DB_PORT = os.getenv('DB_PORT', '5432')
    DB_NAME = os.getenv('DB_NAME', 'churn_db')

    try:
        engine = create_engine(
            f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        )
        with engine.connect():
            pass
        logger.info(
            "数据库连接成功",
            extra=get_extra(STAGE_DB_CONNECT, host=DB_HOST, port=DB_PORT, db=DB_NAME)
        )
        return engine
    except SQLAlchemyError as e:
        error_info = get_error_info(ErrorCode.DB_CONNECTION_FAILED)
        logger.error(
            f"数据库连接失败: {str(e)}",
            extra=get_extra(
                STAGE_DB_CONNECT,
                ErrorCode.DB_CONNECTION_FAILED,
                error_info["suggestion"],
                error_details=str(e),
                host=DB_HOST,
                port=DB_PORT
            )
        )
        raise ConnectionError(f"{error_info['message']}: {str(e)}")


def load_and_engineer(engine) -> pd.DataFrame:
    logger.info("开始加载和特征工程", extra=get_extra(STAGE_DATA_LOAD))

    try:
        df = pd.read_sql("SELECT * FROM customers", engine)
        logger.info(
            f"从数据库加载 {len(df)} 行数据",
            extra=get_extra(STAGE_DATA_LOAD, rows=len(df))
        )
    except SQLAlchemyError as e:
        error_info = get_error_info(ErrorCode.DB_QUERY_ERROR)
        logger.error(
            f"数据库查询失败: {str(e)}",
            extra=get_extra(
                STAGE_DATA_LOAD,
                ErrorCode.DB_QUERY_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        raise RuntimeError(f"{error_info['message']}: {str(e)}")

    logger.info("开始特征工程", extra=get_extra(STAGE_DATA_ENGINEER))

    if 'churn' not in df.columns:
        error_info = get_error_info(ErrorCode.MODEL_TRAINING_DATA_ERROR)
        logger.error(
            "训练数据缺少目标变量 churn",
            extra=get_extra(
                STAGE_DATA_ENGINEER,
                ErrorCode.MODEL_TRAINING_DATA_ERROR,
                error_info["suggestion"]
            )
        )
        raise ValueError(error_info["message"])

    df['churn'] = df['churn'].str.lower().map({'yes': 1, 'no': 0})
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')

    base = [
        'tenure', 'monthly_charges', 'total_charges',
        'contract', 'gender', 'senior_citizen', 'partner', 'dependents',
        'internet_service', 'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies',
        'paperless_billing', 'payment_method'
    ]

    missing_cols = [col for col in base if col not in df.columns]
    if missing_cols:
        error_info = get_error_info(ErrorCode.MODEL_TRAINING_DATA_ERROR)
        logger.error(
            f"训练数据缺少必要特征: {missing_cols}",
            extra=get_extra(
                STAGE_DATA_ENGINEER,
                ErrorCode.MODEL_TRAINING_DATA_ERROR,
                error_info["suggestion"],
                missing_columns=missing_cols
            )
        )
        raise ValueError(f"{error_info['message']}: 缺少列 {missing_cols}")

    df = df[base + ['churn']].dropna()

    if df.empty:
        error_info = get_error_info(ErrorCode.MODEL_TRAINING_DATA_ERROR)
        logger.error(
            "清洗后训练数据为空",
            extra=get_extra(
                STAGE_DATA_ENGINEER,
                ErrorCode.MODEL_TRAINING_DATA_ERROR,
                error_info["suggestion"]
            )
        )
        raise ValueError(error_info["message"])

    df['avg_charge_per_month'] = df['total_charges'] / (df['tenure'] + 1e-3)
    svc_cols = [
        'multiple_lines', 'online_security', 'online_backup',
        'device_protection', 'tech_support',
        'streaming_tv', 'streaming_movies'
    ]
    df['services_count'] = df[svc_cols].apply(
        lambda row: sum(str(x).lower() == 'yes' for x in row),
        axis=1
    )
    df['tenure_bucket'] = pd.cut(
        df['tenure'],
        bins=[-1, 12, 24, 48, np.inf],
        labels=['0-12', '12-24', '24-48', '48+']
    )

    logger.info(
        f"特征工程完成，最终 {len(df)} 行训练数据",
        extra=get_extra(STAGE_DATA_ENGINEER, rows=len(df))
    )

    return df


def build_preprocessor():
    logger.info("构建数据预处理管道", extra=get_extra(STAGE_MODEL_TRAIN))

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


def train_and_tune(X_train, y_train):
    logger.info(
        f"开始模型训练和超参数调优，训练集大小: {len(X_train)}",
        extra=get_extra(STAGE_MODEL_TRAIN, train_size=len(X_train))
    )

    try:
        preprocessor = build_preprocessor()

        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('model', GradientBoostingClassifier(random_state=42))
        ])

        param_dist = {
            'model__n_estimators': [100, 200, 300, 500],
            'model__learning_rate': [0.01, 0.03, 0.05, 0.1],
            'model__max_depth': [3, 5, 7],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__min_samples_split': [2, 5, 10],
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
            verbose=0,
            random_state=42
        )
        search.fit(X_train, y_train)

        logger.info(
            f"模型训练完成，最佳 CV ROC AUC: {search.best_score_:.4f}",
            extra=get_extra(
                STAGE_MODEL_TRAIN,
                best_score=search.best_score_,
                best_params=search.best_params_
            )
        )

        return search.best_estimator_
    except Exception as e:
        error_info = get_error_info(ErrorCode.MODEL_TRAINING_ERROR)
        logger.error(
            f"模型训练失败: {str(e)}",
            extra=get_extra(
                STAGE_MODEL_TRAIN,
                ErrorCode.MODEL_TRAINING_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        raise RuntimeError(f"{error_info['message']}: {str(e)}")


def find_best_threshold(y_true, y_proba):
    logger.info("寻找最佳分类阈值", extra=get_extra(STAGE_THRESHOLD_TUNE))

    best_thr, best_f1 = 0.5, 0
    for thr in np.linspace(0.1, 0.9, 81):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    logger.info(
        f"最佳阈值: {best_thr:.2f}, 最佳 F1: {best_f1:.4f}",
        extra=get_extra(STAGE_THRESHOLD_TUNE, threshold=best_thr, f1=best_f1)
    )

    return best_thr, best_f1


def evaluate_and_report(model, X_test, y_test, threshold):
    logger.info(
        f"开始模型评估，测试集大小: {len(X_test)}",
        extra=get_extra(STAGE_MODEL_EVALUATE, test_size=len(X_test))
    )

    try:
        os.makedirs('reports', exist_ok=True)

        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= threshold).astype(int)

        cr = classification_report(y_test, preds)
        with open('reports/classification_report.txt', 'w') as f:
            f.write(cr)

        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots()
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Stay', 'Churn'])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Stay', 'Churn'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        for i in (0, 1):
            for j in (0, 1):
                ax.text(j, i, cm[i, j], ha='center', va='center')
        fig.savefig('reports/confusion_matrix.png')
        plt.close(fig)

        fig2, ax2 = plt.subplots()
        RocCurveDisplay.from_predictions(y_test, proba, ax=ax2)
        fig2.savefig('reports/roc_curve.png')
        plt.close(fig2)

        auc = roc_auc_score(y_test, proba)
        f1v = f1_score(y_test, preds)
        md = f"""# Gradient Boosting Churn Model Report

**Test ROC AUC:** {auc:.4f}
**Test F1 (@thr={threshold:.2f}):** {f1v:.3f}

## Classification Report
```
{cr}
```

![](confusion_matrix.png) ![](roc_curve.png)
"""
        with open('reports/model_report.md', 'w') as f:
            f.write(md)

        logger.info(
            f"模型评估完成，ROC AUC: {auc:.4f}, F1: {f1v:.4f}",
            extra=get_extra(STAGE_MODEL_EVALUATE, auc=auc, f1=f1v)
        )

        return {
            "roc_auc": auc,
            "f1_score": f1v,
            "threshold": threshold,
            "classification_report": cr
        }
    except Exception as e:
        logger.error(
            f"模型评估失败: {str(e)}",
            extra=get_extra(
                STAGE_MODEL_EVALUATE,
                ErrorCode.MODEL_TRAINING_ERROR,
                error_details=str(e)
            )
        )
        raise


def save_model(model, model_path='model.pkl'):
    logger.info(
        f"保存模型到: {model_path}",
        extra=get_extra(STAGE_MODEL_SAVE, path=model_path)
    )

    try:
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(
            "模型保存成功",
            extra=get_extra(STAGE_MODEL_SAVE, path=model_path)
        )
    except Exception as e:
        error_info = get_error_info(ErrorCode.MODEL_SAVE_ERROR)
        logger.error(
            f"模型保存失败: {str(e)}",
            extra=get_extra(
                STAGE_MODEL_SAVE,
                ErrorCode.MODEL_SAVE_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        raise RuntimeError(f"{error_info['message']}: {str(e)}")


def main():
    try:
        engine = get_db_engine()
        df = load_and_engineer(engine)

        X = df.drop('churn', axis=1)
        y = df['churn']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        logger.info(
            f"数据集划分完成，训练集: {len(X_train)}, 测试集: {len(X_test)}",
            extra=get_extra(STAGE_DATA_SPLIT, train_size=len(X_train), test_size=len(X_test))
        )

        gbm_pipe = train_and_tune(X_train, y_train)

        proba_test = gbm_pipe.predict_proba(X_test)[:, 1]
        thr, f1v = find_best_threshold(y_test, proba_test)

        metrics = evaluate_and_report(gbm_pipe, X_test, y_test, thr)

        save_model(gbm_pipe)

        logger.info(
            "模型训练流程完成",
            extra=get_extra("completed", **metrics)
        )
        print("✅ 模型训练完成！")

    except Exception as e:
        logger.critical(
            f"模型训练流程失败: {str(e)}",
            extra=get_extra("failed", error_details=str(e))
        )
        print(f"❌ 模型训练失败: {str(e)}")
        raise


if __name__ == '__main__':
    main()

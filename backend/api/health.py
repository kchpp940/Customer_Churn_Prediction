import os
import json
import time
from typing import Dict, Any
from datetime import datetime, timezone


MODEL_PATH = os.getenv('MODEL_PATH', '../model.pkl')
MODEL_META_PATH = os.getenv('MODEL_META_PATH', '../../model_meta.json')
REPORTS_DIR = os.getenv('REPORTS_DIR', '../reports')

DB_USER = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST = os.getenv('DB_HOST', 'postgres')
DB_PORT = os.getenv('DB_PORT', '5432')
DB_NAME = os.getenv('DB_NAME', 'churn_db')


def check_model(model: Any, model_load_error: str = None) -> Dict[str, Any]:
    result = {
        "loaded": model is not None,
        "path": MODEL_PATH,
        "path_exists": os.path.exists(MODEL_PATH),
    }
    if model_load_error:
        result["load_error"] = model_load_error
    if result["path_exists"]:
        stat = os.stat(MODEL_PATH)
        result["size_bytes"] = stat.st_size
        result["last_modified"] = datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat()
    if model is not None:
        result["model_type"] = type(model).__name__
        if hasattr(model, 'predict_proba'):
            result["supports_proba"] = True
    return result


def check_database() -> Dict[str, Any]:
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(
            f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        )
        start = time.time()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            conn.execute(text("SELECT COUNT(*) FROM customers"))
        latency_ms = (time.time() - start) * 1000
        return {
            "status": "healthy",
            "latency_ms": round(latency_ms, 2),
            "host": DB_HOST,
            "port": DB_PORT,
            "database": DB_NAME
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "host": DB_HOST,
            "port": DB_PORT,
            "database": DB_NAME
        }


def check_training_artifacts() -> Dict[str, Any]:
    artifacts = {
        "model_file": MODEL_PATH,
        "model_meta": MODEL_META_PATH,
        "reports_dir": REPORTS_DIR,
        "classification_report": os.path.join(REPORTS_DIR, "classification_report.txt"),
        "confusion_matrix": os.path.join(REPORTS_DIR, "confusion_matrix.png"),
        "roc_curve": os.path.join(REPORTS_DIR, "roc_curve.png"),
        "model_report": os.path.join(REPORTS_DIR, "model_report.md"),
    }
    result = {}
    for name, path in artifacts.items():
        result[name] = {
            "path": path,
            "exists": os.path.exists(path)
        }
        if result[name]["exists"] and os.path.isfile(path):
            result[name]["size_bytes"] = os.path.getsize(path)
    return result


def check_model_meta() -> Dict[str, Any]:
    result = {
        "path": MODEL_META_PATH,
        "exists": os.path.exists(MODEL_META_PATH)
    }
    if result["exists"]:
        try:
            with open(MODEL_META_PATH, 'r') as f:
                meta = json.load(f)
            result["valid_json"] = True
            result["version"] = meta.get("version")
            result["updated_at"] = meta.get("updated_at")
            result["threshold"] = meta.get("threshold")
            if "metrics" in meta:
                result["metrics"] = {
                    "accuracy": meta["metrics"].get("accuracy"),
                    "roc_auc": meta["metrics"].get("roc_auc"),
                    "f1_score": meta["metrics"].get("f1_score"),
                    "train_samples": meta["metrics"].get("train_samples"),
                    "test_samples": meta["metrics"].get("test_samples"),
                }
        except Exception as e:
            result["valid_json"] = False
            result["parse_error"] = str(e)
    return result


def check_config() -> Dict[str, Any]:
    required_env = ["DB_USER", "DB_PASSWORD", "DB_HOST", "DB_PORT", "DB_NAME"]
    env_status = {}
    for var in required_env:
        value = os.getenv(var)
        env_status[var] = {
            "set": value is not None and value != "",
            "value": "***" if var == "DB_PASSWORD" and value else (value or "")
        }
    return {
        "env_vars": env_status,
        "model_path": MODEL_PATH,
        "reports_dir": REPORTS_DIR
    }


def get_uptime(start_time: float) -> str:
    uptime_seconds = time.time() - start_time
    days, rem = divmod(int(uptime_seconds), 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def run_lightweight_checks(model: Any) -> Dict[str, Any]:
    return {
        "model": check_model(model)
    }


def run_detailed_checks(model: Any, model_load_error: str = None) -> Dict[str, Any]:
    return {
        "model": check_model(model, model_load_error),
        "database": check_database(),
        "model_meta": check_model_meta(),
        "training_artifacts": check_training_artifacts(),
        "configuration": check_config()
    }


def determine_lightweight_status(checks: Dict[str, Any]) -> str:
    """
    轻量检查的状态判定：只看模型是否加载。
    """
    return "healthy" if checks["model"]["loaded"] else "unhealthy"


def determine_detailed_status(checks: Dict[str, Any]) -> str:
    """
    详细检查的状态判定：
    - unhealthy: 模型加载失败
    - degraded: 模型正常但数据库异常
    - healthy: 模型和数据库都正常
    """
    model_ok = checks["model"]["loaded"]
    db_ok = checks["database"]["status"] == "healthy"

    if not model_ok:
        return "unhealthy"
    elif not db_ok:
        return "degraded"
    else:
        return "healthy"

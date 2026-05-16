import streamlit as st
import requests
from typing import Optional, Dict, Any, Tuple


class FrontendError(Exception):
    def __init__(self, message: str, error_type: str = "unknown", status_code: Optional[int] = None):
        self.message = message
        self.error_type = error_type
        self.status_code = status_code
        super().__init__(message)


ERROR_PREFIX: Dict[str, str] = {
    "connection": "🔌 连接错误",
    "timeout": "⏱️ 请求超时",
    "validation": "⚠️ 参数错误",
    "business": "❌ 业务错误",
    "http": "🌐 HTTP 错误",
    "network": "📡 网络错误",
    "empty": "📭 数据为空",
    "missing": "🔍 字段缺失",
    "db_connection": "🗄️ 数据库连接错误",
    "db_auth": "🔐 数据库认证错误",
    "db_missing_table": "📋 数据表不存在",
    "db_error": "💾 数据库错误",
    "unknown": "❓ 未知错误",
}


def show_error(message: str, error_type: str) -> None:
    prefix = ERROR_PREFIX.get(error_type, "❌ 错误")
    st.error(f"{prefix}: {message}")


def handle_exception(e: Exception) -> FrontendError:
    if isinstance(e, FrontendError):
        return e
    if isinstance(e, requests.Timeout):
        return FrontendError("请求超时，请检查网络连接后重试。", "timeout")
    if isinstance(e, requests.ConnectionError):
        return FrontendError("无法连接到服务器，请检查后端服务是否正常运行。", "connection")
    if isinstance(e, requests.TooManyRedirects):
        return FrontendError("请求重定向次数过多，请联系管理员。", "unknown")
    if isinstance(e, requests.RequestException):
        return FrontendError(f"网络请求错误: {str(e)}", "network")
    error_msg = str(e).lower()
    if "connection" in error_msg or "connect" in error_msg or "could not connect" in error_msg:
        return FrontendError("无法连接到数据库，请检查数据库服务是否正常运行。", "db_connection")
    if "authentication" in error_msg or "password" in error_msg or "role" in error_msg:
        return FrontendError("数据库认证失败，请检查用户名和密码配置。", "db_auth")
    if "relation" in error_msg and "does not exist" in error_msg:
        return FrontendError("数据库表不存在，请确认数据已正确导入。", "db_missing_table")
    if "column" in error_msg and "does not exist" in error_msg:
        return FrontendError("数据库字段缺失，请检查表结构是否正确。", "missing")
    if "timeout" in error_msg:
        return FrontendError("数据库查询超时，请稍后重试。", "timeout")
    if "permission" in error_msg or "denied" in error_msg:
        return FrontendError("数据库权限不足，请联系管理员。", "db_auth")
    return FrontendError(f"{str(e)}", "unknown")


def validate_dataframe(df, required_columns=None) -> Tuple[bool, Optional[str], Optional[str]]:
    if df is None or df.empty:
        return False, "数据库中没有查询到任何客户数据。", "empty"
    if required_columns:
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            return False, f"缺少必需字段: {', '.join(missing_cols)}", "missing"
    return True, None, None


def check_columns(df, columns) -> Tuple[bool, list]:
    if df is None or df.empty:
        return False, columns
    missing = [col for col in columns if col not in df.columns]
    return len(missing) == 0, missing


def warn_missing_columns(missing_cols: list) -> None:
    if missing_cols:
        st.warning(f"⚠️ 缺少可选字段: {', '.join(missing_cols)}，部分功能可能无法正常展示。")

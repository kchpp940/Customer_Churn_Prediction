import pandas as pd
from sqlalchemy import create_engine
import requests
import os

# Database configuration
DB_USER     = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST     = os.getenv('DB_HOST', 'postgres')
DB_PORT     = os.getenv('DB_PORT', '5432')
DB_NAME     = os.getenv('DB_NAME', 'churn_db')

# API configuration
API_URL = os.getenv('API_URL', 'http://localhost:8000')

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def load_data():
    """Load customer data from PostgreSQL."""
    query = "SELECT * FROM customers"
    df = pd.read_sql(query, engine)
    return df


def api_request(method, endpoint, **kwargs):
    """
    Make an API request with proper error handling.
    
    Args:
        method: HTTP method ('get' or 'post')
        endpoint: API endpoint (e.g., '/predict')
        **kwargs: Additional arguments to pass to requests method
    
    Returns:
        Response object on success, None on failure
    """
    url = f"{API_URL}{endpoint}"
    
    try:
        if method.lower() == 'get':
            response = requests.get(url, timeout=30, **kwargs)
        elif method.lower() == 'post':
            response = requests.post(url, timeout=30, **kwargs)
        else:
            return None, "Unsupported HTTP method"
        
        return response, None
    except requests.exceptions.ConnectionError:
        return None, (
            f"无法连接到后端 API 服务。\n"
            f"请确保后端服务正在运行，并且 API 地址配置正确。\n"
            f"当前配置的 API 地址: {API_URL}"
        )
    except requests.exceptions.Timeout:
        return None, "请求超时，请稍后重试。"
    except requests.exceptions.RequestException as e:
        return None, f"API 请求失败: {str(e)}"

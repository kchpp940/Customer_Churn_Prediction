import pandas as pd
from sqlalchemy import create_engine
import os
import streamlit as st

REQUIRED_FIELDS = [
    'customer_id', 'churn', 'contract', 'monthly_charges',
    'tenure', 'gender', 'senior_citizen', 'partner', 'dependents',
    'internet_service', 'paperless_billing', 'payment_method',
    'multiple_lines', 'online_security', 'online_backup',
    'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies'
]

DB_USER     = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST     = os.getenv('DB_HOST', 'postgres')
DB_PORT     = os.getenv('DB_PORT', '5432')
DB_NAME     = os.getenv('DB_NAME', 'churn_db')

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

@st.cache_data(show_spinner=False)
def load_data():
    """Load customer data from PostgreSQL with error handling."""
    try:
        query = "SELECT * FROM customers"
        df = pd.read_sql(query, engine)
    except Exception as e:
        return None, f"无法连接到数据库: {str(e)}"

    if df.empty:
        return None, "数据库为空，没有客户数据可展示"

    missing_fields = [f for f in REQUIRED_FIELDS if f not in df.columns]
    if missing_fields:
        return df, f"缺少必需字段: {', '.join(missing_fields)}，部分功能可能无法正常显示"

    return df, None

import pandas as pd
from sqlalchemy import create_engine
import os
from frontend_errors import validate_dataframe, handle_exception, FrontendError

DB_USER     = os.getenv('DB_USER', 'user')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST     = os.getenv('DB_HOST', 'postgres')
DB_PORT     = os.getenv('DB_PORT', '5432')
DB_NAME     = os.getenv('DB_NAME', 'churn_db')

REQUIRED_COLUMNS = [
    'churn', 'tenure', 'monthly_charges', 'contract', 'gender',
    'senior_citizen', 'partner', 'dependents', 'internet_service',
    'paperless_billing', 'payment_method'
]

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def load_data() -> pd.DataFrame:
    try:
        query = "SELECT * FROM customers"
        df = pd.read_sql(query, engine)
        is_valid, message, error_type = validate_dataframe(df, REQUIRED_COLUMNS)
        if not is_valid:
            raise FrontendError(message, error_type)
        return df
    except FrontendError:
        raise
    except Exception as e:
        raise handle_exception(e)

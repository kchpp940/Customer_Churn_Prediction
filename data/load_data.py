import os
import sys
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common.logging_config import setup_logger, get_extra
from common.errors import ErrorCode, get_error_info

logger = setup_logger("data_import")

REQUIRED_COLUMNS = [
    'customerID', 'tenure', 'MonthlyCharges', 'TotalCharges',
    'Contract', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'InternetService', 'PaperlessBilling', 'PaymentMethod', 'Churn'
]

COLUMN_MAPPING = {
    'customerID': 'customer_id',
    'SeniorCitizen': 'senior_citizen',
    'PhoneService': 'phone_service',
    'MultipleLines': 'multiple_lines',
    'InternetService': 'internet_service',
    'OnlineSecurity': 'online_security',
    'OnlineBackup': 'online_backup',
    'DeviceProtection': 'device_protection',
    'TechSupport': 'tech_support',
    'StreamingTV': 'streaming_tv',
    'StreamingMovies': 'streaming_movies',
    'PaperlessBilling': 'paperless_billing',
    'MonthlyCharges': 'monthly_charges',
    'TotalCharges': 'total_charges',
    'PaymentMethod': 'payment_method',
    'Churn': 'churn',
    'Partner': 'partner',
    'Dependents': 'dependents',
    'Contract': 'contract'
}

STAGE_CSV_LOAD = "csv_load"
STAGE_CSV_VALIDATE = "csv_validate"
STAGE_CSV_CLEAN = "csv_clean"
STAGE_DB_CONNECT = "db_connect"
STAGE_DB_INSERT = "db_insert"


def validate_csv_columns(df: pd.DataFrame) -> list:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return missing


def load_csv(csv_file_path: str) -> pd.DataFrame:
    logger.info(
        f"开始加载 CSV 文件: {csv_file_path}",
        extra=get_extra(STAGE_CSV_LOAD, file_path=csv_file_path)
    )

    if not os.path.exists(csv_file_path):
        error_info = get_error_info(ErrorCode.CSV_FILE_NOT_FOUND)
        logger.error(
            f"CSV 文件不存在: {csv_file_path}",
            extra=get_extra(
                STAGE_CSV_LOAD,
                ErrorCode.CSV_FILE_NOT_FOUND,
                error_info["suggestion"],
                file_path=csv_file_path
            )
        )
        raise FileNotFoundError(f"{error_info['message']}: {csv_file_path}")

    try:
        df = pd.read_csv(csv_file_path)
        logger.info(
            f"CSV 文件加载成功，共 {len(df)} 行数据",
            extra=get_extra(STAGE_CSV_LOAD, rows=len(df))
        )
        return df
    except Exception as e:
        error_info = get_error_info(ErrorCode.CSV_READ_ERROR)
        logger.error(
            f"CSV 文件读取失败: {str(e)}",
            extra=get_extra(
                STAGE_CSV_LOAD,
                ErrorCode.CSV_READ_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        raise RuntimeError(f"{error_info['message']}: {str(e)}")


def validate_and_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(
        "开始验证和清洗数据",
        extra=get_extra(STAGE_CSV_VALIDATE, initial_rows=len(df))
    )

    missing_cols = validate_csv_columns(df)
    if missing_cols:
        error_info = get_error_info(ErrorCode.CSV_MISSING_REQUIRED_COLUMNS)
        logger.error(
            f"CSV 缺少必要字段: {missing_cols}",
            extra=get_extra(
                STAGE_CSV_VALIDATE,
                ErrorCode.CSV_MISSING_REQUIRED_COLUMNS,
                error_info["suggestion"],
                missing_columns=missing_cols
            )
        )
        raise ValueError(f"{error_info['message']}: {missing_cols}")

    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()

    missing_counts = df.isna().sum()
    if missing_counts.sum() > 0:
        logger.warning(
            f"检测到缺失值: {missing_counts.to_dict()}",
            extra=get_extra(STAGE_CSV_CLEAN, missing_counts=missing_counts.to_dict())
        )

    df = df.rename(columns=COLUMN_MAPPING)

    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    initial_rows = df.shape[0]
    df = df.dropna(subset=['total_charges'])
    dropped_rows = initial_rows - df.shape[0]
    if dropped_rows > 0:
        logger.warning(
            f"删除了 {dropped_rows} 行包含无效 total_charges 的数据",
            extra=get_extra(STAGE_CSV_CLEAN, dropped_rows=dropped_rows)
        )

    initial_rows = df.shape[0]
    df = df.drop_duplicates(subset=['customer_id'])
    duplicates_removed = initial_rows - df.shape[0]
    if duplicates_removed > 0:
        logger.warning(
            f"删除了 {duplicates_removed} 行重复数据",
            extra=get_extra(STAGE_CSV_CLEAN, duplicates_removed=duplicates_removed)
        )

    df['senior_citizen'] = df['senior_citizen'].astype(int)

    if df.empty:
        error_info = get_error_info(ErrorCode.CSV_EMPTY_DATA)
        logger.error(
            "清洗后数据为空",
            extra=get_extra(
                STAGE_CSV_CLEAN,
                ErrorCode.CSV_EMPTY_DATA,
                error_info["suggestion"]
            )
        )
        raise ValueError(error_info["message"])

    logger.info(
        f"数据验证和清洗完成，最终 {len(df)} 行有效数据",
        extra=get_extra(STAGE_CSV_CLEAN, final_rows=len(df))
    )

    return df


def get_db_engine():
    logger.info("正在连接数据库", extra=get_extra(STAGE_DB_CONNECT))

    db_user = os.getenv('DB_USER', 'user')
    db_password = os.getenv('DB_PASSWORD', 'password')
    db_host = os.getenv('DB_HOST', 'localhost')
    db_port = os.getenv('DB_PORT', '5432')
    db_name = os.getenv('DB_NAME', 'churn_db')

    try:
        engine = create_engine(
            f'postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}'
        )
        with engine.connect():
            pass
        logger.info(
            "数据库连接成功",
            extra=get_extra(STAGE_DB_CONNECT, host=db_host, port=db_port, db=db_name)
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
                host=db_host,
                port=db_port
            )
        )
        raise ConnectionError(f"{error_info['message']}: {str(e)}")


def insert_data_to_db(df: pd.DataFrame, engine) -> None:
    logger.info(
        f"开始将 {len(df)} 行数据插入数据库",
        extra=get_extra(STAGE_DB_INSERT, rows=len(df))
    )

    try:
        df.to_sql('customers', engine, if_exists='append', index=False)
        logger.info(
            f"数据插入成功，共 {len(df)} 行",
            extra=get_extra(STAGE_DB_INSERT, rows=len(df))
        )
    except SQLAlchemyError as e:
        error_info = get_error_info(ErrorCode.DB_INSERT_ERROR)
        logger.error(
            f"数据插入数据库失败: {str(e)}",
            extra=get_extra(
                STAGE_DB_INSERT,
                ErrorCode.DB_INSERT_ERROR,
                error_info["suggestion"],
                error_details=str(e)
            )
        )
        raise RuntimeError(f"{error_info['message']}: {str(e)}")


def main():
    csv_file_path = os.getenv('CSV_FILE_PATH', 'data/Telco-Customer-Churn.csv')

    try:
        df = load_csv(csv_file_path)
        df = validate_and_clean_data(df)
        engine = get_db_engine()
        insert_data_to_db(df, engine)
        logger.info(
            "数据导入流程完成",
            extra=get_extra("completed", rows_imported=len(df))
        )
        print("✅ 数据导入成功！")
    except Exception as e:
        logger.critical(
            f"数据导入流程失败: {str(e)}",
            extra=get_extra("failed", error_details=str(e))
        )
        print(f"❌ 数据导入失败: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()

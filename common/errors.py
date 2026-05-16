from typing import Dict, Optional


class ErrorCode:
    CSV_FILE_NOT_FOUND = "CSV_1001"
    CSV_READ_ERROR = "CSV_1002"
    CSV_MISSING_REQUIRED_COLUMNS = "CSV_1003"
    CSV_INVALID_DATA_TYPE = "CSV_1004"
    CSV_EMPTY_DATA = "CSV_1005"

    DB_CONNECTION_FAILED = "DB_2001"
    DB_QUERY_ERROR = "DB_2002"
    DB_INSERT_ERROR = "DB_2003"
    DB_TABLE_NOT_FOUND = "DB_2004"

    MODEL_NOT_FOUND = "MODEL_3001"
    MODEL_LOAD_ERROR = "MODEL_3002"
    MODEL_PREDICTION_ERROR = "MODEL_3003"
    MODEL_TRAINING_ERROR = "MODEL_3004"
    MODEL_TRAINING_DATA_ERROR = "MODEL_3005"
    MODEL_SAVE_ERROR = "MODEL_3006"

    API_INVALID_INPUT = "API_4001"
    API_SERVICE_UNAVAILABLE = "API_4002"
    API_INTERNAL_ERROR = "API_4003"
    API_TRAINING_IN_PROGRESS = "API_4004"


ERROR_MESSAGES: Dict[str, Dict[str, str]] = {
    ErrorCode.CSV_FILE_NOT_FOUND: {
        "message": "CSV 文件未找到",
        "suggestion": "请检查文件路径是否正确，确保文件存在于指定位置。"
    },
    ErrorCode.CSV_READ_ERROR: {
        "message": "CSV 文件读取失败",
        "suggestion": "请检查文件是否损坏，是否为有效的 CSV 格式。"
    },
    ErrorCode.CSV_MISSING_REQUIRED_COLUMNS: {
        "message": "CSV 缺少必要字段",
        "suggestion": "请确保 CSV 包含所有必要的列：customerID, tenure, MonthlyCharges, TotalCharges, Contract 等。"
    },
    ErrorCode.CSV_INVALID_DATA_TYPE: {
        "message": "CSV 数据类型错误",
        "suggestion": "请检查数值字段是否包含非数字字符，分类字段是否为有效值。"
    },
    ErrorCode.CSV_EMPTY_DATA: {
        "message": "CSV 数据为空",
        "suggestion": "请确保 CSV 文件包含有效的数据行。"
    },
    ErrorCode.DB_CONNECTION_FAILED: {
        "message": "数据库连接失败",
        "suggestion": "请检查数据库服务是否启动，连接配置（主机、端口、用户名、密码）是否正确。"
    },
    ErrorCode.DB_QUERY_ERROR: {
        "message": "数据库查询失败",
        "suggestion": "请检查表是否存在，SQL 语法是否正确。"
    },
    ErrorCode.DB_INSERT_ERROR: {
        "message": "数据插入数据库失败",
        "suggestion": "请检查数据格式是否与表结构匹配，是否有主键冲突。"
    },
    ErrorCode.DB_TABLE_NOT_FOUND: {
        "message": "数据库表不存在",
        "suggestion": "请先运行数据库初始化脚本创建 customers 表。"
    },
    ErrorCode.MODEL_NOT_FOUND: {
        "message": "模型文件不存在",
        "suggestion": "请先训练模型并确保 model.pkl 文件存在于正确路径。"
    },
    ErrorCode.MODEL_LOAD_ERROR: {
        "message": "模型加载失败",
        "suggestion": "请检查模型文件是否损坏，pickle 版本是否兼容。"
    },
    ErrorCode.MODEL_PREDICTION_ERROR: {
        "message": "模型预测失败",
        "suggestion": "请检查输入数据格式是否正确，特征是否完整。"
    },
    ErrorCode.MODEL_TRAINING_ERROR: {
        "message": "模型训练失败",
        "suggestion": "请检查训练数据质量，调整超参数或增加数据量。"
    },
    ErrorCode.MODEL_TRAINING_DATA_ERROR: {
        "message": "训练数据错误",
        "suggestion": "请检查训练数据是否包含目标变量 churn，且数据格式正确。"
    },
    ErrorCode.MODEL_SAVE_ERROR: {
        "message": "模型保存失败",
        "suggestion": "请检查文件系统权限，确保有写入权限。"
    },
    ErrorCode.API_INVALID_INPUT: {
        "message": "输入参数无效",
        "suggestion": "请检查请求参数格式和取值范围是否符合要求。"
    },
    ErrorCode.API_SERVICE_UNAVAILABLE: {
        "message": "服务暂不可用",
        "suggestion": "模型正在加载或训练中，请稍后重试。"
    },
    ErrorCode.API_INTERNAL_ERROR: {
        "message": "服务器内部错误",
        "suggestion": "请联系技术支持，查看服务端日志获取详细信息。"
    },
    ErrorCode.API_TRAINING_IN_PROGRESS: {
        "message": "模型正在训练中",
        "suggestion": "请等待当前训练任务完成后再发起新的训练请求。"
    },
}


def get_error_info(error_code: str) -> Dict[str, str]:
    return ERROR_MESSAGES.get(error_code, {
        "message": "未知错误",
        "suggestion": "请联系技术支持。"
    })

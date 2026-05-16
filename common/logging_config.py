import logging
import sys
from typing import Optional

try:
    from pythonjsonlogger import jsonlogger
except ImportError:
    jsonlogger = None


def setup_logger(name: str, log_level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)

    if jsonlogger is not None:
        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(module)s %(funcName)s %(message)s %(stage)s %(error_code)s %(suggestion)s",
            rename_fields={"levelname": "level", "asctime": "timestamp"},
            timestamp=True
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s - %(message)s | stage=%(stage)s error_code=%(error_code)s suggestion=%(suggestion)s"
        )

    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def get_extra(
    stage: str,
    error_code: Optional[str] = None,
    suggestion: Optional[str] = None,
    **kwargs
) -> dict:
    extra = {
        "stage": stage,
        "error_code": error_code or "",
        "suggestion": suggestion or "",
    }
    extra.update(kwargs)
    return extra

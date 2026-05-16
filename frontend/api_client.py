import os
import requests
from typing import Optional, Dict, Any
from frontend_errors import FrontendError

API_URL = os.getenv("API_URL", "http://backend:8000")
REQUEST_TIMEOUT = 30


def _parse_error_response(response: requests.Response) -> FrontendError:
    status_code = response.status_code
    try:
        error_data = response.json()
        if isinstance(error_data, dict):
            detail = error_data.get("detail") or error_data.get("message") or error_data.get("error")
            if detail:
                if isinstance(detail, list):
                    messages = []
                    for item in detail:
                        if isinstance(item, dict):
                            loc = "->".join(str(x) for x in item.get("loc", []))
                            msg = item.get("msg", "")
                            messages.append(f"{loc}: {msg}" if loc else msg)
                        else:
                            messages.append(str(item))
                    return FrontendError("; ".join(messages), "validation", status_code)
                return FrontendError(str(detail), "business", status_code)
    except Exception:
        pass
    return FrontendError(response.text, "http", status_code)


def api_request(
    method: str,
    endpoint: str,
    params: Optional[Dict[str, Any]] = None,
    json: Optional[Dict[str, Any]] = None,
    files: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    timeout: int = REQUEST_TIMEOUT,
) -> Dict[str, Any]:
    url = f"{API_URL.rstrip('/')}/{endpoint.lstrip('/')}"
    try:
        response = requests.request(
            method=method.upper(),
            url=url,
            params=params,
            json=json,
            files=files,
            data=data,
            timeout=timeout,
        )
        if response.status_code == 200:
            try:
                result = response.json()
                if isinstance(result, dict) and not result:
                    raise FrontendError("服务器返回了空数据。", "empty")
                if not isinstance(result, dict):
                    raise FrontendError("服务器返回的数据格式不正确。", "missing")
                return result
            except ValueError:
                raise FrontendError("服务器返回的数据格式不正确。", "missing")
        else:
            raise _parse_error_response(response)
    except FrontendError:
        raise
    except Exception as e:
        from frontend_errors import handle_exception
        raise handle_exception(e)


def api_get(endpoint: str, params: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    return api_request("GET", endpoint, params=params, **kwargs)


def api_post(endpoint: str, json: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    return api_request("POST", endpoint, json=json, **kwargs)


def api_upload(endpoint: str, files: Dict[str, Any], data: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    return api_request("POST", endpoint, files=files, data=data, **kwargs)

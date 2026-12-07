"""Nạp mô hình một lần và cache kết quả dự báo (đường dẫn đổi bằng AQI_MODEL_PATH)."""

import os
import threading
from pathlib import Path

import forecaster as F
import forecast_log

MODEL_PATH = Path(os.environ.get("AQI_MODEL_PATH",
                                 Path(__file__).parent / "models" / "aqi_forecast_models.pkl.gz"))

_lock = threading.Lock()
_status = {"loaded": False, "error": None, "info": None}
_cache = {}
_CACHE_MAX = 200


def _ensure_loaded() -> bool:
    with _lock:
        if _status["loaded"] or _status["error"]:
            return _status["loaded"]
        try:
            payload = F.load_models(MODEL_PATH)
            _status["loaded"] = True
            _status["info"] = {"n_models": len(payload["models"]), "created_at": payload["created_at"]}
            print(f"[forecast] Đã nạp {len(payload['models'])} mô hình từ {MODEL_PATH}")
        except FileNotFoundError:
            _status["error"] = f"Chưa có file mô hình ({MODEL_PATH.name}) trong thư mục models/"
        except Exception as exc:
            _status["error"] = f"Không nạp được mô hình: {exc!r}"
        if _status["error"]:
            print(f"[forecast] {_status['error']}")
        return _status["loaded"]


def model_status() -> dict:
    _ensure_loaded()
    return dict(_status)


def get_forecast(location: str, history, weather, cache_key, log: bool = False) -> dict:
    """Kết quả forecaster.predict hoặc {"error": ...}; cache theo (location, cache_key)."""
    if not _ensure_loaded():
        return {"error": _status["error"]}
    key = (location, cache_key)
    if key in _cache:
        return _cache[key]
    if history is None or history.empty:
        result = {"error": "Chưa có lịch sử AQI"}
    elif weather is None or weather.empty:
        result = {"error": "Chưa có dự báo thời tiết Open-Meteo (đang tải hoặc API lỗi)"}
    else:
        try:
            with _lock:
                result = F.predict(location, history, weather)
            if log:
                forecast_log.log_model_forecast(location, result)
        except (ValueError, KeyError) as exc:
            result = {"error": str(exc).strip("'\"")}
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = result
    return result

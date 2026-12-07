"""Nồng độ ô nhiễm từ OpenWeather; không có OPENWEATHER_API_KEY thì dùng dữ liệu giả lập."""

import os
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

API_KEY = os.environ.get("OPENWEATHER_API_KEY", "")
HISTORY_HOURS = 96
BASE_URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"
CURRENT_URL = "https://api.openweathermap.org/data/2.5/air_pollution"


def is_mock_mode() -> bool:
    return not API_KEY


def _payload_to_df(payload: dict) -> pd.DataFrame:
    rows = []
    for item in payload.get("list", []):
        comp = item["components"]
        rows.append({
            "datetime_utc": pd.to_datetime(item["dt"], unit="s", utc=True),
            "pm2_5": comp.get("pm2_5"), "pm10": comp.get("pm10"),
            "so2": comp.get("so2"), "no2": comp.get("no2"),
            "co": comp.get("co"), "o3": comp.get("o3"),
        })
    return pd.DataFrame(rows)


# Gói miễn phí giới hạn 60 lượt gọi/phút
MIN_CALL_INTERVAL = 1.05
_rate_lock = threading.Lock()
_last_call = [0.0]


def _throttled_get(url: str, params: dict) -> requests.Response:
    with _rate_lock:
        wait = _last_call[0] + MIN_CALL_INTERVAL - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r


def _fetch_real(lat: float, lon: float) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(hours=HISTORY_HOURS)
    params = {
        "lat": lat, "lon": lon,
        "start": int(start_dt.timestamp()), "end": int(end_dt.timestamp()),
        "appid": API_KEY,
    }
    return _payload_to_df(_throttled_get(BASE_URL, params).json())


def fetch_current(lat: float, lon: float) -> pd.DataFrame:
    """Giờ hiện tại (History API thường trễ vài giờ); rỗng nếu lỗi hoặc ở chế độ giả lập."""
    if is_mock_mode():
        return pd.DataFrame()
    try:
        return _payload_to_df(_throttled_get(CURRENT_URL, {"lat": lat, "lon": lon, "appid": API_KEY}).json())
    except requests.exceptions.RequestException:
        return pd.DataFrame()


def _fetch_mock(lat: float, lon: float, seed: int) -> pd.DataFrame:
    """Dữ liệu giả lập theo chu kỳ ngày đêm, seed cố định theo tỉnh."""
    rng = np.random.default_rng(seed)
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [end_dt - timedelta(hours=h) for h in range(HISTORY_HOURS - 1, -1, -1)]
    hours = np.array([t.hour for t in times])

    base = 40 + 25 * np.sin(2 * np.pi * (hours - 6) / 24) * -1 + 25
    base = np.clip(base + rng.normal(0, 12, len(times)), 3, 300)

    pm10 = base * 1.2 + rng.normal(0, 5, len(times))
    so2 = np.abs(rng.normal(5, 3, len(times)))
    no2 = np.abs(rng.normal(15, 6, len(times)))
    co = np.abs(rng.normal(400, 150, len(times)))
    o3 = np.abs(60 + 30 * np.sin(2 * np.pi * (hours - 13) / 24) + rng.normal(0, 10, len(times)))

    return pd.DataFrame({
        "datetime_utc": times, "pm2_5": base, "pm10": pm10,
        "so2": so2, "no2": no2, "co": co, "o3": o3,
    })


def fetch_recent_hours(location: str, lat: float, lon: float,
                       max_retries: int = 2) -> tuple[pd.DataFrame, bool]:
    """Trả về (lịch sử, is_simulated); is_simulated=True khi có khóa API nhưng API lỗi liên tục."""
    if is_mock_mode():
        return _fetch_mock(lat, lon, seed=zlib.crc32(location.encode("utf-8"))), False

    for attempt in range(max_retries):
        try:
            df = _fetch_real(lat, lon)
            if not df.empty:
                return df, False
        except requests.exceptions.RequestException:
            time.sleep(2)
    return _fetch_mock(lat, lon, seed=zlib.crc32(location.encode("utf-8"))), True

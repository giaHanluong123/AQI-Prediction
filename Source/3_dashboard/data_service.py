"""Thread nền lấy dữ liệu 34 tỉnh, tính AQI và lưu cache; callback Dash chỉ đọc cache."""

import time
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from locations import LOCATIONS
from openweather_client import fetch_recent_hours, fetch_current, is_mock_mode
from weather_forecast_client import fetch_forecast_weather
from aqi_utils import compute_hourly_aqi, aqi_category
import forecast_log

HISTORY_TTL_SECONDS = 60 * 60
CURRENT_TTL_SECONDS = 10 * 60
FORECAST_WEATHER_TTL_SECONDS = 60 * 60
MAX_WORKERS = 4

_state_lock = threading.Lock()
_state = {
    "version": 0,               # tăng khi có dữ liệu mới
    "summary_df": None,
    "history_by_location": {},
    "forecast_weather_by_location": {},
    "timestamp": 0.0,
}
_raw_history = {}
_raw_current = {}
_raw_simulated = {}             # True nếu tỉnh đang dùng dữ liệu giả lập do API lỗi
_raw_fcst_weather = {}
_history_ts = [0.0]
_current_ts = [0.0]
_fcst_weather_ts = [0.0]

_force_event = threading.Event()
_thread_started = threading.Event()
_start_lock = threading.Lock()


def _merge_history_current(history_df: pd.DataFrame, current_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([history_df, current_df], ignore_index=True)
    if df.empty:
        return df
    # Trùng giờ thì giữ bản mới nhất
    df["datetime_utc"] = df["datetime_utc"].dt.floor("h")
    df = df.drop_duplicates(subset="datetime_utc", keep="last").sort_values("datetime_utc")
    return df.reset_index(drop=True)


def _build_summary(merged_by_location: dict, simulated: dict) -> tuple[pd.DataFrame, dict]:
    summary_rows = []
    history_by_location = {}

    for loc in LOCATIONS:
        raw = merged_by_location.get(loc["location"])
        if raw is None or raw.empty:
            continue
        aqi_df = compute_hourly_aqi(raw)
        history_by_location[loc["location"]] = aqi_df

        if not aqi_df["aqi_vn_h"].notna().any():
            continue
        latest = aqi_df.dropna(subset=["aqi_vn_h"]).iloc[-1]

        category, color = aqi_category(latest["aqi_vn_h"])
        summary_rows.append({
            "location": loc["location"],
            "province": loc["province"],
            "lat": loc["lat"],
            "lon": loc["lon"],
            "aqi": round(float(latest["aqi_vn_h"])),
            "dominant": latest["aqi_vn_dominant_h"],
            "category": category,
            "color": color,
            "updated_at": latest["datetime_utc"],
            "is_simulated": bool(simulated.get(loc["location"], False)),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("aqi", ascending=False).reset_index(drop=True)
    summary_df.insert(0, "rank", range(1, len(summary_df) + 1))
    return summary_df, history_by_location


def _publish() -> None:
    merged = {
        loc["location"]: _merge_history_current(
            _raw_history.get(loc["location"], pd.DataFrame()),
            pd.DataFrame() if _raw_simulated.get(loc["location"]) else _raw_current.get(loc["location"], pd.DataFrame()))
        for loc in LOCATIONS
    }
    summary_df, history_by_location = _build_summary(merged, _raw_simulated)
    if not is_mock_mode():
        forecast_log.log_observed(history_by_location, _raw_simulated)

    with _state_lock:
        _state["summary_df"] = summary_df
        _state["history_by_location"] = history_by_location
        _state["forecast_weather_by_location"] = dict(_raw_fcst_weather)
        _state["timestamp"] = time.time()
        _state["version"] += 1


def _refresh(force: bool = False) -> None:
    now = time.time()
    # force chỉ tải lại giờ hiện tại
    need_history = not _raw_history or now - _history_ts[0] > HISTORY_TTL_SECONDS
    need_current = force or need_history or now - _current_ts[0] > CURRENT_TTL_SECONDS
    need_fcst = not _raw_fcst_weather or now - _fcst_weather_ts[0] > FORECAST_WEATHER_TTL_SECONDS
    if not (need_current or need_fcst):
        return

    # Open-Meteo chạy ở pool riêng vì không chung rate limit với OpenWeather
    weather_pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    fcst_futures = (
        {loc["location"]: weather_pool.submit(fetch_forecast_weather, loc["lat"], loc["lon"]) for loc in LOCATIONS}
        if need_fcst else {}
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        if need_history:
            history_locs = LOCATIONS
        elif need_current:
            # Chỉ thử lại các tỉnh đang giả lập
            history_locs = [loc for loc in LOCATIONS if _raw_simulated.get(loc["location"])]
        else:
            history_locs = []
        if history_locs:
            histories = pool.map(lambda loc: fetch_recent_hours(loc["location"], loc["lat"], loc["lon"]),
                                 history_locs)
            for loc, (df, simulated) in zip(history_locs, histories):
                _raw_history[loc["location"]] = df
                _raw_simulated[loc["location"]] = simulated
        if need_history:
            _history_ts[0] = time.time()

        for location, fut in fcst_futures.items():
            df = fut.result()
            if not df.empty or location not in _raw_fcst_weather:
                _raw_fcst_weather[location] = df
        if fcst_futures:
            _fcst_weather_ts[0] = time.time()
        weather_pool.shutdown()

        # Lần tải đầu: hiển thị ngay khi có lịch sử
        if need_history and _state["summary_df"] is None:
            _publish()

        if need_current:
            currents = pool.map(lambda loc: fetch_current(loc["lat"], loc["lon"]), LOCATIONS)
            for loc, df in zip(LOCATIONS, currents):
                _raw_current[loc["location"]] = df
            _current_ts[0] = time.time()

    _publish()


def _forecast_all() -> None:
    """Dự báo trước cho mọi tỉnh có dữ liệu thật mỗi khi dữ liệu đổi."""
    if is_mock_mode():
        return
    from forecast_service import get_forecast
    with _state_lock:
        summary_df, hist, wx, version = (_state["summary_df"], _state["history_by_location"],
                                         _state["forecast_weather_by_location"], _state["version"])
    if summary_df is None:
        return
    for _, row in summary_df[~summary_df["is_simulated"]].iterrows():
        w = wx.get(row["location"])
        get_forecast(row["location"], hist.get(row["location"]), w,
                     cache_key=(version, None if w is None else len(w)), log=True)


def _refresh_loop() -> None:
    last_version = -1
    while True:
        force = _force_event.is_set()
        _force_event.clear()
        try:
            _refresh(force=force)
            if _state["version"] != last_version:
                last_version = _state["version"]
                _forecast_all()
        except Exception as exc:
            print(f"[data_service] Lỗi khi làm mới dữ liệu: {exc!r}")
        _force_event.wait(timeout=60)


def start_background_refresh() -> None:
    with _start_lock:
        if _thread_started.is_set():
            return
        threading.Thread(target=_refresh_loop, daemon=True, name="aqi-refresh").start()
        _thread_started.set()


def get_forecast_weather(location: str) -> pd.DataFrame | None:
    """Khí tượng Open-Meteo của tỉnh, None nếu chưa có."""
    with _state_lock:
        return _state["forecast_weather_by_location"].get(location)


def get_dashboard_data(force_refresh: bool = False):
    """Trả về (summary_df, history_by_location, version, is_mock); summary_df là None khi chưa tải xong."""
    start_background_refresh()
    if force_refresh:
        _force_event.set()

    with _state_lock:
        summary_df = _state["summary_df"]
        return (
            summary_df.copy() if summary_df is not None else None,
            _state["history_by_location"],
            _state["version"],
            is_mock_mode(),
        )

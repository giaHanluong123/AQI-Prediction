"""Thời tiết theo giờ từ Open-Meteo, quy đổi về thang đo NASA POWER."""

import pandas as pd
import requests

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_MAP = {
    "temperature_2m": "T2M",
    "relative_humidity_2m": "RH2M",
    "wind_speed_10m": "WS10M",
    "shortwave_radiation": "ALLSKY_SFC_SW_DWN",
    "surface_pressure": "PS",
    "precipitation": "PRECTOTCORR",
}
# Chỉ dùng để hiển thị
DISPLAY_MAP = {
    "wind_direction_10m": "wind_dir",   # độ, hướng gió thổi tới (0 = gió bắc)
    "cloud_cover": "cloud",             # %
    "is_day": "is_day",                 # 1 = ban ngày
}
PAST_DAYS = 4
FORECAST_DAYS = 3

PARAM_LABELS = {
    "T2M": ("Nhiệt độ", "°C"),
    "RH2M": ("Độ ẩm", "%"),
    "WS10M": ("Gió (10m)", "m/s"),
    "PRECTOTCORR": ("Lượng mưa", "mm/h"),
    "PS": ("Áp suất", "kPa"),
    "ALLSKY_SFC_SW_DWN": ("Bức xạ", "MJ/m²/h"),
}


def fetch_forecast_weather(lat: float, lon: float, max_retries: int = 2) -> pd.DataFrame:
    """datetime_utc và 6 biến khí tượng theo thang NASA POWER; rỗng nếu API lỗi."""
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ",".join([*HOURLY_MAP, *DISPLAY_MAP]),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
        "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS,
    }
    data = None
    for _ in range(max_retries):
        try:
            r = requests.get(OPEN_METEO_URL, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()["hourly"]
            break
        except (requests.exceptions.RequestException, KeyError, ValueError):
            data = None
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data).rename(columns=HOURLY_MAP | DISPLAY_MAP)
    df["datetime_utc"] = pd.to_datetime(df.pop("time"), utc=True)
    df["ALLSKY_SFC_SW_DWN"] = df["ALLSKY_SFC_SW_DWN"] * 0.0036  # W/m² -> MJ/m²/giờ
    df["PS"] = df["PS"] / 10.0  # hPa -> kPa
    value_cols = [c for c in [*HOURLY_MAP.values(), *DISPLAY_MAP.values()] if c in df.columns]
    return df[["datetime_utc"] + value_cols].astype({c: float for c in value_cols}).sort_values("datetime_utc").reset_index(drop=True)

"""Tính VN_AQI theo giờ (NowCast, QĐ 1459/QĐ-TCMT), giống notebook xây dựng bộ dữ liệu."""

import numpy as np
import pandas as pd

BP_O3_1H = [
    (0, 160, 0, 50), (160, 200, 50, 100), (200, 300, 100, 150),
    (300, 400, 150, 200), (400, 800, 200, 300), (800, 1000, 300, 400),
    (1000, 1200, 400, 500),
]
BP_CO = [
    (0, 10000, 0, 50), (10000, 30000, 50, 100), (30000, 45000, 100, 150),
    (45000, 60000, 150, 200), (60000, 90000, 200, 300), (90000, 120000, 300, 400),
    (120000, 150000, 400, 500),
]
BP_SO2 = [
    (0, 125, 0, 50), (125, 350, 50, 100), (350, 550, 100, 150),
    (550, 800, 150, 200), (800, 1600, 200, 300), (1600, 2100, 300, 400),
    (2100, 2630, 400, 500),
]
BP_NO2 = [
    (0, 100, 0, 50), (100, 200, 50, 100), (200, 700, 100, 150),
    (700, 1200, 150, 200), (1200, 2350, 200, 300), (2350, 3100, 300, 400),
    (3100, 3850, 400, 500),
]
BP_PM10 = [
    (0, 50, 0, 50), (50, 150, 50, 100), (150, 250, 100, 150),
    (250, 350, 150, 200), (350, 420, 200, 300), (420, 500, 300, 400),
    (500, 600, 400, 500),
]
BP_PM25 = [
    (0, 25, 0, 50), (25, 50, 50, 100), (50, 80, 100, 150),
    (80, 150, 150, 200), (150, 250, 200, 300), (250, 350, 300, 400),
    (350, 500, 400, 500),
]

POLLUTANT_NAMES = {
    "aqi_pm25_h": "PM2.5", "aqi_pm10_h": "PM10", "aqi_so2_h": "SO2",
    "aqi_no2_h": "NO2", "aqi_co_h": "CO", "aqi_o3_h": "O3",
}

# Mức AQI và màu theo QĐ 1459
AQI_LEVELS = [
    (0, 50, "Tốt", "#00E400"),
    (51, 100, "Trung bình", "#FFFF00"),
    (101, 150, "Kém", "#FF7E00"),
    (151, 200, "Xấu", "#FF0000"),
    (201, 300, "Rất xấu", "#8F3F97"),
    (301, 500, "Nguy hại", "#7E0023"),
]


def aqi_category(aqi_value):
    """Trả về (mức, màu); AQI được làm tròn trước khi xếp mức."""
    if aqi_value is None or (isinstance(aqi_value, float) and np.isnan(aqi_value)):
        return "Không xác định", "#9E9E9E"
    v = int(np.floor(float(aqi_value) + 0.5))
    for lo, hi, label, color in AQI_LEVELS:
        if v <= hi:
            return label, color
    return "Nguy hại", "#7E0023"


def interp_bp_vectorized(conc: np.ndarray, bps) -> np.ndarray:
    conc = np.asarray(conc, dtype=float)
    result = np.full(conc.shape, np.nan)
    for bp_lo, bp_hi, i_lo, i_hi in bps:
        mask = (conc >= bp_lo) & (conc <= bp_hi) & ~np.isnan(conc)
        if bp_hi == bp_lo:
            result[mask] = i_lo
        else:
            result[mask] = (i_hi - i_lo) / (bp_hi - bp_lo) * (conc[mask] - bp_lo) + i_lo
    bp_max = bps[-1][1]
    result[(conc > bp_max) & ~np.isnan(conc)] = 500
    return np.round(result)


def compute_nowcast_series(values: np.ndarray) -> np.ndarray:
    """NowCast 12 giờ; values xếp theo thời gian tăng dần."""
    n = len(values)
    out = np.full(n, np.nan)
    for t in range(n):
        window = values[max(0, t - 11): t + 1]
        w = window[::-1]  # w[0] là giờ hiện tại
        last3 = w[:3]
        if np.sum(~np.isnan(last3)) < 2:
            continue
        valid = ~np.isnan(w)
        if valid.sum() == 0:
            continue
        cmax, cmin = np.nanmax(w), np.nanmin(w)
        if cmax <= 0:
            out[t] = 0.0
            continue
        scaled_rate = (cmax - cmin) / cmax
        weight = max(1 - scaled_rate, 0.5)
        exponents = np.arange(len(w))
        weights = np.where(valid, weight ** exponents, 0.0)
        denom = weights.sum()
        if denom == 0:
            continue
        out[t] = np.nansum(weights * np.where(valid, w, 0.0)) / denom
    return out


def compute_hourly_aqi(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """Thêm NowCast, AQI từng thông số, aqi_vn_h và chất chính (aqi_vn_dominant_h)."""
    df = df_hourly.sort_values("datetime_utc").reset_index(drop=True).copy()

    df["pm2_5_nowcast"] = compute_nowcast_series(df["pm2_5"].to_numpy())
    df["pm10_nowcast"] = compute_nowcast_series(df["pm10"].to_numpy())

    df["aqi_pm25_h"] = interp_bp_vectorized(df["pm2_5_nowcast"], BP_PM25)
    df["aqi_pm10_h"] = interp_bp_vectorized(df["pm10_nowcast"], BP_PM10)
    df["aqi_so2_h"] = interp_bp_vectorized(df["so2"], BP_SO2)
    df["aqi_no2_h"] = interp_bp_vectorized(df["no2"], BP_NO2)
    df["aqi_co_h"] = interp_bp_vectorized(df["co"], BP_CO)
    df["aqi_o3_h"] = interp_bp_vectorized(df["o3"], BP_O3_1H)

    aqi_cols = list(POLLUTANT_NAMES.keys())
    aqi_matrix = df[aqi_cols]
    has_pm = aqi_matrix[["aqi_pm25_h", "aqi_pm10_h"]].notna().any(axis=1)

    df["aqi_vn_h"] = np.where(has_pm, aqi_matrix.max(axis=1, skipna=True), np.nan)

    def _safe_idxmax(row):
        return row.idxmax() if row.notna().any() else np.nan

    dominant_idx = aqi_matrix.apply(_safe_idxmax, axis=1)
    df["aqi_vn_dominant_h"] = dominant_idx.map(POLLUTANT_NAMES)
    df.loc[~has_pm, "aqi_vn_dominant_h"] = np.nan

    return df

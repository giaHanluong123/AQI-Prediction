"""Mô-đun dùng chung cho notebook thực nghiệm và dashboard.

Quy ước: anchor t là giờ hiện tại; đầu vào là giờ t-71..t, mục tiêu là giờ t+1..t+24."""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ==== 1. HẰNG SỐ & CẤU HÌNH KỊCH BẢN ====
TARGET_COL = "aqi_vn_h"
INPUT_LEN = 72
OUTPUT_LEN = 24
SEED = 42

POLLUTANT_COLS = ["pm2_5_nowcast", "pm10_nowcast", "so2", "no2", "co", "o3"]
WEATHER_COLS = ["T2M", "RH2M", "WS10M", "ALLSKY_SFC_SW_DWN", "PS", "PRECTOTCORR"]
TIME_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
WD_COLS = ["wd_sin", "wd_cos"]          # chỉ có khi dữ liệu có cột WD10M

LAG_HOURS = [1, 3, 6, 12, 24, 48, 72]
ROLL_WINDOWS = [24, 72]
PM_LAGS = list(range(1, 13))            # lag PM2.5/PM10 1..12h (cửa sổ NowCast)
FUT_BLOCKS = {"1_6": (1, 6), "7_12": (7, 12), "13_24": (13, 24)}
REPORT_HORIZONS = (1, 6, 12, 24)

# Kịch bản chính (NB1). target: "abs" = mức tuyệt đối, "delta" = độ thay đổi log so với giờ t.
# features: "B1" = bộ gốc, "B2" = bộ mở rộng.
SCENARIOS = {
    "KB1": {"target": "abs",   "features": "B1", "split": "main"},
    "KB2": {"target": "delta", "features": "B1", "split": "main"},
    "KB3": {"target": "abs",   "features": "B2", "split": "main"},
    "KB4": {"target": "delta", "features": "B2", "split": "main"},
}

# Giai đoạn test của KB6 (mùa ô nhiễm). Có thể đổi trong NB2.
SEASONAL_TEST_PERIOD = ("2025-12-01", "2026-01-31")

MODEL_ORDER = ["Persistence", "LinearRegression", "DecisionTree", "RandomForest", "XGBoost", "LSTM",
               "Ridge_tuned", "XGBoost_tuned", "LSTM_tuned", "XGBoost_global", "LSTM_global",
               "Ensemble_LR_XGB"]


# ==== 2. NẠP DỮ LIỆU ====
def load_data(path):
    df = pd.read_csv(path)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    return df


def has_wind_direction(df_all):
    return "WD10M" in df_all.columns and df_all["WD10M"].notna().mean() > 0.9


def describe_data(df_all):
    print("Shape:", df_all.shape)
    print("Số tỉnh:", df_all["location"].nunique())
    print("Khung thời gian:", df_all["datetime_utc"].min(), "->", df_all["datetime_utc"].max())
    print(f"Tỷ lệ AQI hợp lệ: {df_all[TARGET_COL].notna().mean() * 100:.2f}%")
    print("Có hướng gió WD10M:", has_wind_direction(df_all))


# ==== 3. (TUỲ CHỌN) BỔ SUNG HƯỚNG GIÓ WD10M TỪ NASA POWER ====
def fetch_nasa_power_wind(df_all, time_standard="UTC", sleep_sec=1.0, timeout=180):
    """Tải WD10M theo giờ từ NASA POWER; WS10M tải kèm để kiểm tra độ lệch giờ."""
    import requests

    start = df_all["datetime_utc"].min()
    end = df_all["datetime_utc"].max()
    locs = df_all.groupby("location")[["lat", "lon"]].first()
    frames = []
    for loc, row in locs.iterrows():
        for year in range(start.year, end.year + 1):
            s = max(start, pd.Timestamp(f"{year}-01-01", tz="UTC")).strftime("%Y%m%d")
            e = min(end, pd.Timestamp(f"{year}-12-31", tz="UTC")).strftime("%Y%m%d")
            params = {
                "parameters": "WD10M,WS10M", "community": "RE",
                "longitude": float(row["lon"]), "latitude": float(row["lat"]),
                "start": s, "end": e, "format": "JSON", "time-standard": time_standard,
            }
            r = requests.get("https://power.larc.nasa.gov/api/temporal/hourly/point",
                             params=params, timeout=timeout)
            r.raise_for_status()
            p = r.json()["properties"]["parameter"]
            keys = list(p["WD10M"].keys())
            frames.append(pd.DataFrame({
                "location": loc,
                "datetime_utc": pd.to_datetime(keys, format="%Y%m%d%H", utc=True),
                "WD10M": [p["WD10M"][k] for k in keys],
                "WS10M_nasa": [p["WS10M"][k] for k in keys],
            }))
            time.sleep(sleep_sec)
        print(f"  đã tải {loc}")
    wind = pd.concat(frames, ignore_index=True).replace(-999.0, np.nan)
    return wind.drop_duplicates(["location", "datetime_utc"])


def check_wind_alignment(df_all, wind, max_shift=8):
    """Tìm độ lệch giờ giữa WS10M sẵn có và WS10M_nasa có tương quan cao nhất."""
    m = df_all[["location", "datetime_utc", "WS10M"]].merge(wind, on=["location", "datetime_utc"], how="left")
    out = {}
    for s in range(-max_shift, max_shift + 1):
        shifted = m.groupby("location")["WS10M_nasa"].shift(s)
        out[s] = m["WS10M"].corr(shifted)
    res = pd.Series(out, name="corr")
    print(res.round(4).to_string())
    best = int(res.idxmax())
    print(f"-> Độ lệch khớp nhất: {best} giờ (corr = {res.max():.4f})")
    return best


def add_wind_direction(df_all, wind, shift_hours=0):
    m = df_all.merge(wind[["location", "datetime_utc", "WD10M"]], on=["location", "datetime_utc"], how="left")
    if shift_hours:
        m["WD10M"] = m.groupby("location")["WD10M"].shift(shift_hours)
    return m


# ==== 4. XÂY DỮ LIỆU CHO MỘT TỈNH ====
def _add_time_features(df):
    h, dow, month = df["datetime_utc"].dt.hour, df["datetime_utc"].dt.dayofweek, df["datetime_utc"].dt.month
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return df


def _prepare_frame(df_loc, use_wd):
    df = (df_loc.sort_values("datetime_utc").drop_duplicates("datetime_utc")
          .set_index("datetime_utc").asfreq("1h").reset_index())
    cols = POLLUTANT_COLS + [TARGET_COL]
    df[cols] = df[cols].interpolate(limit=3, limit_direction="both")
    df = _add_time_features(df)
    if use_wd:
        rad = np.deg2rad(df["WD10M"])
        df["wd_sin"], df["wd_cos"] = np.sin(rad), np.cos(rad)
    return df


def _future_matrix(series, horizons=OUTPUT_LEN):
    """(n, horizons): cột h-1 = giá trị ở giờ t+h."""
    return np.stack([series.shift(-h).to_numpy(dtype=float) for h in range(1, horizons + 1)], axis=1)


def _tabular_frame(df, feature_set, use_wd):
    a = df[TARGET_COL]
    f = {}
    for h in LAG_HOURS:
        f[f"aqi_lag{h}h"] = a.shift(h)
    f["aqi_t"] = a
    roll24_mean = None
    for w in ROLL_WINDOWS:
        roll = a.shift(1).rolling(w, min_periods=max(3, w // 4))
        f[f"aqi_roll{w}h_mean"] = roll.mean()
        f[f"aqi_roll{w}h_std"] = roll.std()
        f[f"aqi_roll{w}h_min"] = roll.min()
        f[f"aqi_roll{w}h_max"] = roll.max()
        if w == 24:
            roll24_mean = f["aqi_roll24h_mean"]
    for c in POLLUTANT_COLS + WEATHER_COLS + TIME_COLS:
        f[c] = df[c]

    if feature_set == "B1":
        # Khí tượng tương lai theo từng giờ: 6 biến x 24 giờ
        for c in WEATHER_COLS:
            for h in range(1, OUTPUT_LEN + 1):
                f[f"{c}_fut{h}h"] = df[c].shift(-h)
    elif feature_set == "B2":
        wcols = WEATHER_COLS + (WD_COLS if use_wd else [])
        if use_wd:
            for c in WD_COLS:
                f[c] = df[c]
        # Khí tượng tương lai tổng hợp theo khối 1-6h, 7-12h, 13-24h
        for c in wcols:
            fut = _future_matrix(df[c])
            for name, (s, e) in FUT_BLOCKS.items():
                blk = fut[:, s - 1:e]
                f[f"{c}_fut{name}_mean"] = blk.mean(axis=1)
                if c == "PRECTOTCORR":
                    f[f"{c}_fut{name}_sum"] = blk.sum(axis=1)
                if c in ("WS10M", "T2M"):
                    f[f"{c}_fut{name}_min"] = blk.min(axis=1)
                    f[f"{c}_fut{name}_max"] = blk.max(axis=1)
        # Đặc trưng biến thiên
        f["aqi_diff1h"] = a - a.shift(1)
        f["aqi_diff3h"] = a - a.shift(3)
        f["aqi_diff24h"] = a - a.shift(24)
        f["aqi_ratio_roll24"] = a / (roll24_mean + 1.0)
        # Lag nồng độ bụi 1..12h
        for h in PM_LAGS:
            f[f"pm25_lag{h}h"] = df["pm2_5_nowcast"].shift(h)
            f[f"pm10_lag{h}h"] = df["pm10_nowcast"].shift(h)
    else:
        raise ValueError(f"feature_set không hợp lệ: {feature_set}")
    return pd.DataFrame(f, index=df.index)


def _seq_columns(feature_set, use_wd):
    """Cột cho nhánh lịch sử (72h) và nhánh khí tượng tương lai (24h) của LSTM."""
    hist = [TARGET_COL] + POLLUTANT_COLS + WEATHER_COLS + TIME_COLS
    fut = list(WEATHER_COLS)
    if feature_set == "B2":
        hist = hist + ["aqi_dlog1h", "aqi_dlog3h"] + (WD_COLS if use_wd else [])
        fut = fut + (WD_COLS if use_wd else [])
    return hist, fut


def _seq_frame(df, feature_set, use_wd):
    hist_cols, fut_cols = _seq_columns(feature_set, use_wd)
    s = pd.DataFrame(index=df.index)
    for c in [TARGET_COL] + POLLUTANT_COLS:
        s[c] = np.log1p(df[c].clip(lower=0))
    for c in WEATHER_COLS + TIME_COLS + (WD_COLS if use_wd else []):
        s[c] = df[c]
    la = np.log1p(df[TARGET_COL].clip(lower=0))
    s["aqi_dlog1h"] = la - la.shift(1)
    s["aqi_dlog3h"] = la - la.shift(3)
    return s[hist_cols].to_numpy(dtype=float), df[fut_cols].to_numpy(dtype=float)


def _window_ok(row_ok, t_idx, start_off, end_off):
    """True nếu mọi dòng trong [t+start_off, t+end_off] đều hợp lệ."""
    n = len(row_ok)
    cs = np.concatenate([[0], np.cumsum(~row_ok)])
    lo, hi = t_idx + start_off, t_idx + end_off
    inside = (lo >= 0) & (hi <= n - 1)
    lo_c, hi_c = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    bad = cs[hi_c + 1] - cs[lo_c]
    return inside & (bad == 0)


class LocationData:
    """Toàn bộ dữ liệu của 1 tỉnh + tập anchor chung cho mọi kịch bản/mô hình."""

    def __init__(self, df_loc, use_wd):
        self.location = df_loc["location"].iloc[0]
        self.lat, self.lon = float(df_loc["lat"].iloc[0]), float(df_loc["lon"].iloc[0])
        self.use_wd = use_wd
        self.df = _prepare_frame(df_loc, use_wd)
        n = len(self.df)
        t_all = np.arange(n)

        y_all = _future_matrix(self.df[TARGET_COL])
        ok = ~np.isnan(y_all).any(axis=1) & ~np.isnan(self.df[TARGET_COL].to_numpy())
        ok &= (t_all >= INPUT_LEN - 1) & (t_all <= n - 1 - OUTPUT_LEN)
        # Hợp lệ với cả hai bộ đặc trưng dạng bảng
        for fs in ("B1", "B2"):
            ok &= ~_tabular_frame(self.df, fs, use_wd).isna().any(axis=1).to_numpy()
        # Hợp lệ với cả hai bộ đặc trưng dạng chuỗi (LSTM)
        for fs in ("B1", "B2"):
            H, F = _seq_frame(self.df, fs, use_wd)
            ok &= _window_ok(~np.isnan(H).any(axis=1), t_all, -(INPUT_LEN - 1), 0)
            ok &= _window_ok(~np.isnan(F).any(axis=1), t_all, 1, OUTPUT_LEN)

        self.anchors = t_all[ok]
        self.times = self.df["datetime_utc"].to_numpy()[self.anchors]
        self.aqi_t = self.df[TARGET_COL].to_numpy(dtype=float)[self.anchors]
        self.y = y_all[self.anchors]

    def __len__(self):
        return len(self.anchors)

    def tabular(self, feature_set):
        tab = _tabular_frame(self.df, feature_set, self.use_wd)
        return tab.to_numpy(dtype=np.float32)[self.anchors], list(tab.columns)

    def sequences(self, feature_set):
        from numpy.lib.stride_tricks import sliding_window_view
        H, F = _seq_frame(self.df, feature_set, self.use_wd)
        Hw = sliding_window_view(H, INPUT_LEN, axis=0)      # (n-71, nF, 72), cửa sổ i = dòng i..i+71
        Fw = sliding_window_view(F, OUTPUT_LEN, axis=0)     # (n-23, nFf, 24)
        Xh = Hw[self.anchors - (INPUT_LEN - 1)].transpose(0, 2, 1).astype(np.float32)
        Xf = Fw[self.anchors + 1].transpose(0, 2, 1).astype(np.float32)
        return Xh, Xf


_CACHE = {}


def get_location(df_all, loc, use_wd):
    key = (loc, use_wd)
    if key not in _CACHE:
        _CACHE[key] = LocationData(df_all[df_all["location"] == loc], use_wd)
    return _CACHE[key]


def clear_cache():
    _CACHE.clear()


# ==== 5. CHIA TRAIN / VAL / TEST ====
def make_split(ld, cfg, train_frac=0.70, val_frac=0.15):
    """Chỉ số train/val/test trong ld.anchors.
    main: chia theo thời gian 70/15/15.
    seasonal: test nằm trong test_period, bỏ vùng đệm hai bên; val là khối liền trước vùng đệm."""
    n = len(ld)
    mode = cfg.get("split", "main")
    if mode == "main":
        a, b = int(n * train_frac), int(n * (train_frac + val_frac))
        idx = np.arange(n)
        return {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}
    if mode == "seasonal":
        start, end = cfg.get("test_period", SEASONAL_TEST_PERIOD)
        t0 = pd.Timestamp(start, tz="UTC")
        t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
        times = pd.to_datetime(ld.times, utc=True)
        test = np.where((times >= t0) & (times + pd.Timedelta(hours=OUTPUT_LEN) <= t1))[0]
        buffer_lo = t0 - pd.Timedelta(hours=INPUT_LEN + OUTPUT_LEN)
        buffer_hi = t1 + pd.Timedelta(hours=INPUT_LEN)
        usable = np.where((times < buffer_lo) | (times > buffer_hi))[0]
        before = usable[times[usable] < buffer_lo]
        n_val = int(n * val_frac)
        val = before[-n_val:] if len(before) > n_val else before[len(before) // 2:]
        train = np.setdiff1d(usable, val)
        return {"train": train, "val": val, "test": test}
    raise ValueError(f"split không hợp lệ: {mode}")


def split_report(df_all, loc, cfg=None, use_wd=None):
    """Khoảng thời gian và AQI trung bình của từng tập."""
    cfg = cfg or SCENARIOS["KB1"]
    use_wd = has_wind_direction(df_all) if use_wd is None else use_wd
    ld = get_location(df_all, loc, use_wd)
    sp = make_split(ld, cfg)
    rows = []
    for name, idx in sp.items():
        t = pd.to_datetime(ld.times[idx], utc=True)
        rows.append({"tập": name, "số mẫu": len(idx), "từ": t.min(), "đến": t.max(),
                     "AQI TB (target)": round(float(ld.y[idx].mean()), 1),
                     "AQI max": round(float(ld.y[idx].max()), 1)})
    return pd.DataFrame(rows)


# ==== 6. BIẾN ĐỔI BIẾN MỤC TIÊU ====
def encode_target(y, aqi_t, mode, kind):
    """kind: "linear" (LR/Ridge: học trên log), "tree" (cây: học trên y gốc khi mode=abs)."""
    y = np.clip(y, 0, None)
    if mode == "delta":
        return np.log1p(y) - np.log1p(np.clip(aqi_t, 0, None))[:, None]
    if mode == "abs":
        return np.log1p(y) if kind == "linear" else y
    raise ValueError(mode)


def decode_target(p, aqi_t, mode, kind):
    if mode == "delta":
        out = np.expm1(np.log1p(np.clip(aqi_t, 0, None))[:, None] + p)
    elif kind == "linear":
        out = np.expm1(p)
    else:
        out = p
    return np.clip(out, 0, None)


# ==== 7. CÁC MÔ HÌNH (mỗi hàm trả về pred_val, pred_test ở thang gốc + thông tin phụ) ====
LOG_EXACT = set(["aqi_t"] + POLLUTANT_COLS)
LOG_PREFIX = ("aqi_lag", "aqi_roll", "pm25_lag", "pm10_lag")


def _log_idx(names):
    return [i for i, c in enumerate(names) if c in LOG_EXACT or c.startswith(LOG_PREFIX)]


def _linear_prep(X, names, tr):
    """log1p cho các cột nồng độ/AQI, sau đó StandardScaler."""
    from sklearn.preprocessing import StandardScaler
    li = _log_idx(names)

    def tf(Z):
        Z = Z.astype(np.float64, copy=True)
        Z[:, li] = np.log1p(np.clip(Z[:, li], 0, None))
        return Z
    sc = StandardScaler().fit(tf(X[tr]))
    return lambda Z: sc.transform(tf(Z))


def fit_persistence(ld, sp, cfg, params):
    rep = lambda idx: np.repeat(ld.aqi_t[idx][:, None], OUTPUT_LEN, axis=1)
    return rep(sp["val"]), rep(sp["test"]), {}


def fit_linear_regression(ld, sp, cfg, params):
    from sklearn.linear_model import LinearRegression
    X, names = ld.tabular(cfg["features"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    prep = _linear_prep(X, names, tr)
    T = encode_target(ld.y[tr], ld.aqi_t[tr], cfg["target"], "linear")
    m = LinearRegression().fit(prep(X[tr]), T)
    dec = lambda idx: decode_target(m.predict(prep(X[idx])), ld.aqi_t[idx], cfg["target"], "linear")
    return dec(va), dec(te), {"n_features": len(names)}


def fit_ridge_tuned(ld, sp, cfg, params):
    from sklearn.linear_model import Ridge
    X, names = ld.tabular(cfg["features"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    prep = _linear_prep(X, names, tr)
    T = encode_target(ld.y[tr], ld.aqi_t[tr], cfg["target"], "linear")
    Xtr, Xva, Xte = prep(X[tr]), prep(X[va]), prep(X[te])
    best = None
    for alpha in params.get("alphas", [0.01, 0.1, 1, 10, 100, 1000]):
        m = Ridge(alpha=alpha).fit(Xtr, T)
        pv = decode_target(m.predict(Xva), ld.aqi_t[va], cfg["target"], "linear")
        mae = np.abs(pv - ld.y[va]).mean()
        if best is None or mae < best[0]:
            best = (mae, alpha, m, pv)
    _, alpha, m, pv = best
    pt = decode_target(m.predict(Xte), ld.aqi_t[te], cfg["target"], "linear")
    return pv, pt, {"alpha": alpha, "n_features": len(names)}


def _fit_sklearn_tree(model, ld, sp, cfg):
    X, names = ld.tabular(cfg["features"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    T = encode_target(ld.y[tr], ld.aqi_t[tr], cfg["target"], "tree")
    model.fit(X[tr], T)
    dec = lambda idx: decode_target(model.predict(X[idx]), ld.aqi_t[idx], cfg["target"], "tree")
    return dec(va), dec(te), {"n_features": len(names)}


def fit_decision_tree(ld, sp, cfg, params):
    from sklearn.tree import DecisionTreeRegressor
    p = {"max_depth": 12, "min_samples_leaf": 20, "random_state": SEED, **params}
    return _fit_sklearn_tree(DecisionTreeRegressor(**p), ld, sp, cfg)


def fit_random_forest(ld, sp, cfg, params):
    from sklearn.ensemble import RandomForestRegressor
    p = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 20, "n_jobs": -1,
         "random_state": SEED, **params}
    return _fit_sklearn_tree(RandomForestRegressor(**p), ld, sp, cfg)


def fit_xgboost(ld, sp, cfg, params):
    import xgboost as xgb
    from sklearn.multioutput import MultiOutputRegressor
    params = dict(params)
    outer_jobs = params.pop("outer_n_jobs", -1)
    p = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.08, "tree_method": "hist",
         "n_jobs": 1, "random_state": SEED, **params}
    if p.get("device", "cpu") != "cpu":
        outer_jobs = 1          # không chạy song song nhiều model trên cùng 1 GPU
    model = MultiOutputRegressor(xgb.XGBRegressor(**p), n_jobs=outer_jobs)
    return _fit_sklearn_tree(model, ld, sp, cfg)


def _xgb_per_horizon(Xtr, Ttr, Xva, Tva, Xte, params, log=None):
    """Một XGBoost cho mỗi mốc, early stopping trên val."""
    import xgboost as xgb
    p = {"n_estimators": 1500, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.8,
         "colsample_bytree": 0.5, "min_child_weight": 10, "tree_method": "hist",
         "early_stopping_rounds": 100, "eval_metric": "mae", "random_state": SEED, "n_jobs": -1}
    p.update(params)
    pv, pt, best_iters = [], [], []
    for h in range(OUTPUT_LEN):
        m = xgb.XGBRegressor(**p)
        m.fit(Xtr, Ttr[:, h], eval_set=[(Xva, Tva[:, h])], verbose=False)
        pv.append(m.predict(Xva))
        pt.append(m.predict(Xte))
        best_iters.append(int(m.best_iteration))
        if log:
            log(h)
    return np.stack(pv, 1), np.stack(pt, 1), best_iters


def fit_xgboost_tuned(ld, sp, cfg, params):
    X, names = ld.tabular(cfg["features"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    enc = lambda idx: encode_target(ld.y[idx], ld.aqi_t[idx], cfg["target"], "tree")
    pv, pt, iters = _xgb_per_horizon(X[tr], enc(tr), X[va], enc(va), X[te], params)
    dec = lambda p, idx: decode_target(p, ld.aqi_t[idx], cfg["target"], "tree")
    return dec(pv, va), dec(pt, te), {"best_iteration_mean": float(np.mean(iters)), "n_features": len(names)}


# ---- LSTM ----
def _build_lstm(n_hist, n_fut, loss="mse", lr=1e-3, n_locations=None):
    from tensorflow import keras
    from tensorflow.keras import layers
    hist_in = layers.Input(shape=(INPUT_LEN, n_hist), name="historical")
    x = layers.LSTM(50, return_sequences=True)(hist_in)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(50)(x)
    fut_in = layers.Input(shape=(OUTPUT_LEN, n_fut), name="future_weather")
    f = layers.LSTM(16)(fut_in)
    inputs, parts = [hist_in, fut_in], [x, f]
    if n_locations:
        loc_in = layers.Input(shape=(1,), dtype="int32", name="location_id")
        e = layers.Flatten()(layers.Embedding(n_locations, 8)(loc_in))
        inputs.append(loc_in)
        parts.append(e)
    out = layers.Dense(OUTPUT_LEN, activation="linear")(layers.Concatenate()(parts))
    model = keras.Model(inputs=inputs, outputs=out)
    loss_fn = keras.losses.Huber(delta=1.0) if loss == "huber" else "mse"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss_fn)
    return model


def _scale_3d(fit_arr, *arrs):
    from sklearn.preprocessing import MinMaxScaler
    n = fit_arr.shape[2]
    sc = MinMaxScaler().fit(fit_arr.reshape(-1, n))
    return [sc.transform(a.reshape(-1, n)).reshape(a.shape).astype(np.float32) for a in arrs]


class _TargetScaler:
    """abs: log1p(y) -> MinMax. delta: log-diff -> StandardScaler."""

    def __init__(self, mode):
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        self.mode = mode
        self.sc = MinMaxScaler() if mode == "abs" else StandardScaler()

    def _raw(self, y, aqi_t):
        y = np.clip(y, 0, None)
        if self.mode == "abs":
            return np.log1p(y)
        return np.log1p(y) - np.log1p(np.clip(aqi_t, 0, None))[:, None]

    def fit(self, y, aqi_t):
        self.sc.fit(self._raw(y, aqi_t).reshape(-1, 1))
        return self

    def transform(self, y, aqi_t):
        r = self._raw(y, aqi_t)
        return self.sc.transform(r.reshape(-1, 1)).reshape(r.shape).astype(np.float32)

    def inverse(self, p, aqi_t):
        r = self.sc.inverse_transform(p.reshape(-1, 1)).reshape(p.shape)
        if self.mode == "abs":
            out = np.expm1(r)
        else:
            out = np.expm1(np.log1p(np.clip(aqi_t, 0, None))[:, None] + r)
        return np.clip(out, 0, None)


def _lstm_defaults(params):
    p = {"epochs": 60, "patience": 12, "batch_size": 64, "loss": "mse", "lr": 1e-3}
    p.update(params)
    return p


def fit_lstm(ld, sp, cfg, params):
    import tensorflow as tf
    from tensorflow import keras
    p = _lstm_defaults(params)
    keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    Xh, Xf = ld.sequences(cfg["features"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    Htr, Hva, Hte = _scale_3d(Xh[tr], Xh[tr], Xh[va], Xh[te])
    Ftr, Fva, Fte = _scale_3d(Xf[tr], Xf[tr], Xf[va], Xf[te])
    ts = _TargetScaler(cfg["target"]).fit(ld.y[tr], ld.aqi_t[tr])
    Ttr, Tva = ts.transform(ld.y[tr], ld.aqi_t[tr]), ts.transform(ld.y[va], ld.aqi_t[va])
    model = _build_lstm(Xh.shape[2], Xf.shape[2], loss=p["loss"], lr=p["lr"])
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["patience"], restore_best_weights=True)
    hist = model.fit([Htr, Ftr], Ttr, validation_data=([Hva, Fva], Tva), epochs=p["epochs"],
                     batch_size=p["batch_size"], verbose=0, callbacks=[es])
    pv = ts.inverse(model.predict([Hva, Fva], verbose=0), ld.aqi_t[va])
    pt = ts.inverse(model.predict([Hte, Fte], verbose=0), ld.aqi_t[te])
    return pv, pt, {"epochs_run": len(hist.history["loss"]), "n_hist_features": int(Xh.shape[2])}


def fit_lstm_tuned(ld, sp, cfg, params):
    p = {"loss": "huber", "lr": 5e-4, "epochs": 100, "patience": 15, **params}
    return fit_lstm(ld, sp, cfg, p)


FITTERS = {
    "Persistence": fit_persistence,
    "LinearRegression": fit_linear_regression,
    "DecisionTree": fit_decision_tree,
    "RandomForest": fit_random_forest,
    "XGBoost": fit_xgboost,
    "LSTM": fit_lstm,
    "Ridge_tuned": fit_ridge_tuned,
    "XGBoost_tuned": fit_xgboost_tuned,
    "LSTM_tuned": fit_lstm_tuned,
}


# ==== 8. ĐỘ ĐO & LƯU KẾT QUẢ ====
def compute_metrics(y, p):
    err = p - y
    mae_h = np.abs(err).mean(axis=0)
    rmse_h = np.sqrt((err ** 2).mean(axis=0))
    m = {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
         "MAE_by_h": [round(float(v), 4) for v in mae_h],
         "RMSE_by_h": [round(float(v), 4) for v in rmse_h]}
    for h in REPORT_HORIZONS:
        m[f"MAE_h{h}"] = float(mae_h[h - 1])
    return m


def _paths(out_dir, run_name, model_name, loc):
    d = Path(out_dir) / run_name / model_name
    stem = loc.replace(" ", "_")
    return d, d / f"{stem}.json", d / f"{stem}.npz"


def _save_result(out_dir, run_name, model_name, ld, sp, cfg, params, pv, pt, info, elapsed):
    d, jp, npz = _paths(out_dir, run_name, model_name, ld.location)
    d.mkdir(parents=True, exist_ok=True)
    yte = ld.y[sp["test"]]
    t_te = pd.to_datetime(ld.times[sp["test"]], utc=True)
    res = {"run": run_name, "model": model_name, "location": ld.location,
           "config": cfg, "params": {k: v for k, v in params.items() if _jsonable(v)},
           "n_train": int(len(sp["train"])), "n_val": int(len(sp["val"])), "n_test": int(len(sp["test"])),
           "test_from": str(t_te.min()), "test_to": str(t_te.max()),
           "time_sec": round(elapsed, 1), "info": info, **compute_metrics(yte, pt)}
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    np.savez_compressed(npz, pred_val=pv.astype(np.float32), pred_test=pt.astype(np.float32),
                        y_val=ld.y[sp["val"]].astype(np.float32), y_test=yte.astype(np.float32),
                        aqi_t_val=ld.aqi_t[sp["val"]].astype(np.float32),
                        aqi_t_test=ld.aqi_t[sp["test"]].astype(np.float32),
                        times_test=pd.DatetimeIndex(ld.times[sp["test"]]).asi8 // 10**9)
    return res


def _jsonable(v):
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False


def _progress(it, desc):
    try:
        from tqdm.auto import tqdm
        return tqdm(it, desc=desc)
    except ImportError:
        return it


def run_model(run_name, model_name, cfg, df_all, out_dir, locations=None, params=None,
              use_wd=None, force=False, fitter=None):
    """Chạy một mô hình cho mọi tỉnh trong một kịch bản; bỏ qua tỉnh đã có kết quả."""
    params = params or {}
    fitter = fitter or FITTERS[model_name]
    use_wd = has_wind_direction(df_all) if use_wd is None else use_wd
    locations = locations or sorted(df_all["location"].unique())
    done, skipped = 0, 0
    for loc in _progress(locations, f"{run_name} | {model_name}"):
        _, jp, _ = _paths(out_dir, run_name, model_name, loc)
        if jp.exists() and not force:
            skipped += 1
            continue
        ld = get_location(df_all, loc, use_wd)
        if len(ld) < 500:
            print(f"⚠️ Bỏ qua {loc}: chỉ có {len(ld)} mẫu hợp lệ")
            continue
        sp = make_split(ld, cfg)
        t0 = time.time()
        pv, pt, info = fitter(ld, sp, cfg, params)
        _save_result(out_dir, run_name, model_name, ld, sp, cfg, params, pv, pt, info, time.time() - t0)
        done += 1
    print(f"✅ {run_name} | {model_name}: chạy mới {done} tỉnh, bỏ qua (đã có) {skipped} tỉnh")


# ==== 9. MÔ HÌNH CHUNG TOÀN QUỐC (KB5) ====
def _all_locations(df_all, use_wd, locations=None):
    locations = locations or sorted(df_all["location"].unique())
    return [get_location(df_all, loc, use_wd) for loc in locations]


def run_global_xgboost(run_name, cfg, df_all, out_dir, locations=None, params=None, use_wd=None,
                       model_name="XGBoost_global", force=False):
    """XGBoost học chung 34 tỉnh (thêm one-hot tỉnh, lat/lon), checkpoint theo mốc trong _ckpt."""
    params = params or {}
    use_wd = has_wind_direction(df_all) if use_wd is None else use_wd
    lds = _all_locations(df_all, use_wd, locations)
    if not force and all(_paths(out_dir, run_name, model_name, ld.location)[1].exists() for ld in lds):
        print(f"✅ {run_name} | {model_name}: đã có đủ kết quả, bỏ qua")
        return
    n_loc = len(lds)
    parts = {"train": [], "val": [], "test": []}
    meta = []
    for i, ld in enumerate(lds):
        X, names = ld.tabular(cfg["features"])
        extra = np.zeros((len(ld), n_loc + 2), dtype=np.float32)
        extra[:, i] = 1.0
        extra[:, n_loc], extra[:, n_loc + 1] = ld.lat, ld.lon
        Xa = np.hstack([X, extra])
        sp = make_split(ld, cfg)
        for k in parts:
            idx = sp[k]
            T = encode_target(ld.y[idx], ld.aqi_t[idx], cfg["target"], "tree")
            parts[k].append((Xa[idx], T))
        meta.append((ld, sp))
    cat = lambda k, j: np.concatenate([p[j] for p in parts[k]])
    Xtr, Ttr, Xva, Tva, Xte = cat("train", 0), cat("train", 1), cat("val", 0), cat("val", 1), cat("test", 0)
    print(f"Dữ liệu gộp: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}")

    ck = Path(out_dir) / run_name / model_name / "_ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    import xgboost as xgb
    p = {"n_estimators": 2000, "learning_rate": 0.05, "max_depth": 8, "subsample": 0.8,
         "colsample_bytree": 0.5, "min_child_weight": 20, "tree_method": "hist",
         "early_stopping_rounds": 100, "eval_metric": "mae", "random_state": SEED, "n_jobs": -1}
    p.update(params)
    pv_all, pt_all = [], []
    t0 = time.time()
    for h in _progress(range(OUTPUT_LEN), "horizon"):
        f = ck / f"h{h + 1:02d}.npz"
        if f.exists():
            z = np.load(f)
            pv_all.append(z["pv"]); pt_all.append(z["pt"])
            continue
        m = xgb.XGBRegressor(**p)
        m.fit(Xtr, Ttr[:, h], eval_set=[(Xva, Tva[:, h])], verbose=False)
        pv, pt = m.predict(Xva), m.predict(Xte)
        np.savez(f, pv=pv, pt=pt)
        pv_all.append(pv); pt_all.append(pt)
    PV, PT = np.stack(pv_all, 1), np.stack(pt_all, 1)
    elapsed = time.time() - t0
    ov = ot = 0
    for ld, sp in meta:
        nv, nt = len(sp["val"]), len(sp["test"])
        pv = decode_target(PV[ov:ov + nv], ld.aqi_t[sp["val"]], cfg["target"], "tree")
        pt = decode_target(PT[ot:ot + nt], ld.aqi_t[sp["test"]], cfg["target"], "tree")
        ov, ot = ov + nv, ot + nt
        _save_result(out_dir, run_name, model_name, ld, sp, cfg, params, pv, pt,
                     {"global": True, "n_locations": n_loc}, elapsed / n_loc)
    print(f"✅ {run_name} | {model_name}: xong ({elapsed / 60:.1f} phút)")


def run_global_lstm(run_name, cfg, df_all, out_dir, locations=None, params=None, use_wd=None,
                    model_name="LSTM_global", force=False):
    """LSTM học chung 34 tỉnh, có embedding mã tỉnh; luôn dùng mục tiêu delta, X chuẩn hóa theo từng tỉnh."""
    import tensorflow as tf
    from tensorflow import keras
    params = params or {}
    p = {"epochs": 40, "patience": 8, "batch_size": 256, "loss": "huber", "lr": 1e-3, **params}
    use_wd = has_wind_direction(df_all) if use_wd is None else use_wd
    lds = _all_locations(df_all, use_wd, locations)
    if not force and all(_paths(out_dir, run_name, model_name, ld.location)[1].exists() for ld in lds):
        print(f"✅ {run_name} | {model_name}: đã có đủ kết quả, bỏ qua")
        return
    cfg = {**cfg, "target": "delta"}
    keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    ts = _TargetScaler("delta")
    ts.fit(np.concatenate([ld.y[make_split(ld, cfg)["train"]] for ld in lds]),
           np.concatenate([ld.aqi_t[make_split(ld, cfg)["train"]] for ld in lds]))
    data = {"train": [[], [], [], []], "val": [[], [], [], []], "test": [[], [], [], []]}
    meta = []
    for i, ld in enumerate(lds):
        Xh, Xf = ld.sequences(cfg["features"])
        sp = make_split(ld, cfg)
        tr = sp["train"]
        H = _scale_3d(Xh[tr], Xh[tr], Xh[sp["val"]], Xh[sp["test"]])
        F = _scale_3d(Xf[tr], Xf[tr], Xf[sp["val"]], Xf[sp["test"]])
        del Xh, Xf
        for j, k in enumerate(["train", "val", "test"]):
            idx = sp[k]
            data[k][0].append(H[j]); data[k][1].append(F[j])
            data[k][2].append(np.full((len(idx), 1), i, dtype=np.int32))
            data[k][3].append(ts.transform(ld.y[idx], ld.aqi_t[idx]))
        meta.append((ld, sp))
    D = {k: [np.concatenate(v) for v in data[k]] for k in data}
    del data
    print(f"Dữ liệu gộp: train {D['train'][0].shape}, val {D['val'][0].shape}, test {D['test'][0].shape}")
    model = _build_lstm(D["train"][0].shape[2], D["train"][1].shape[2], loss=p["loss"], lr=p["lr"],
                        n_locations=len(lds))
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["patience"], restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(D["train"][:3], D["train"][3], validation_data=(D["val"][:3], D["val"][3]),
                     epochs=p["epochs"], batch_size=p["batch_size"], verbose=2, callbacks=[es])
    PV = model.predict(D["val"][:3], verbose=0, batch_size=1024)
    PT = model.predict(D["test"][:3], verbose=0, batch_size=1024)
    elapsed = time.time() - t0
    ov = ot = 0
    for ld, sp in meta:
        nv, nt = len(sp["val"]), len(sp["test"])
        pv = ts.inverse(PV[ov:ov + nv], ld.aqi_t[sp["val"]])
        pt = ts.inverse(PT[ot:ot + nt], ld.aqi_t[sp["test"]])
        ov, ot = ov + nv, ot + nt
        _save_result(out_dir, run_name, model_name, ld, sp, cfg, p, pv, pt,
                     {"global": True, "epochs_run": len(hist.history["loss"])}, elapsed / len(lds))
    print(f"✅ {run_name} | {model_name}: xong ({elapsed / 60:.1f} phút)")


# ==== 10. ENSEMBLE (KB5): trọng số theo từng horizon, chọn trên tập val ====
def run_ensemble(run_name, out_dir, model_a="Ridge_tuned", model_b="XGBoost_tuned",
                 model_name="Ensemble_LR_XGB", weights=np.linspace(0, 1, 11), force=False):
    da = Path(out_dir) / run_name / model_a
    files = sorted(da.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"Chưa có kết quả {model_a} trong {run_name} — chạy cell đó trước.")
    n_done = 0
    for fa in files:
        jb = Path(out_dir) / run_name / model_b / fa.name
        if not jb.exists():
            print(f"⚠️ Thiếu {model_b} cho {fa.stem}, bỏ qua")
            continue
        loc_json = json.load(open(fa.with_suffix(".json"), encoding="utf-8"))
        loc = loc_json["location"]
        d, jp, npz = _paths(out_dir, run_name, model_name, loc)
        if jp.exists() and not force:
            continue
        A, B = np.load(fa), np.load(jb)
        w_h = []
        for h in range(OUTPUT_LEN):
            maes = [np.abs(w * A["pred_val"][:, h] + (1 - w) * B["pred_val"][:, h] - A["y_val"][:, h]).mean()
                    for w in weights]
            w_h.append(round(float(weights[int(np.argmin(maes))]), 2))
        w = np.array(w_h)[None, :]
        pv = w * A["pred_val"] + (1 - w) * B["pred_val"]
        pt = w * A["pred_test"] + (1 - w) * B["pred_test"]
        d.mkdir(parents=True, exist_ok=True)
        res = {**{k: loc_json[k] for k in ["run", "location", "config", "n_train", "n_val", "n_test",
                                           "test_from", "test_to"]},
               "model": model_name, "params": {"model_a": model_a, "model_b": model_b},
               "time_sec": 0.0, "info": {"weight_a_by_h": w_h},
               **compute_metrics(A["y_test"], pt)}
        json.dump(res, open(jp, "w", encoding="utf-8"), ensure_ascii=False)
        np.savez_compressed(npz, pred_val=pv.astype(np.float32), pred_test=pt.astype(np.float32),
                            y_val=A["y_val"], y_test=A["y_test"], aqi_t_val=A["aqi_t_val"],
                            aqi_t_test=A["aqi_t_test"], times_test=A["times_test"])
        n_done += 1
    print(f"✅ {run_name} | {model_name}: tạo mới {n_done} tỉnh")


# ==== 11. TỔNG HỢP KẾT QUẢ ====
def collect_results(out_dir, runs=None):
    rows = []
    for jp in Path(out_dir).glob("*/*/*.json"):
        r = json.load(open(jp, encoding="utf-8"))
        if runs and r["run"] not in runs:
            continue
        rows.append({k: r[k] for k in ["run", "model", "location", "MAE", "RMSE", "n_train", "n_test",
                                       "test_from", "test_to", "time_sec"]}
                    | {f"MAE_h{h}": r[f"MAE_h{h}"] for h in REPORT_HORIZONS}
                    | {"MAE_by_h": r["MAE_by_h"]})
    df = pd.DataFrame(rows)
    if df.empty:
        print("Chưa có kết quả nào.")
        return df
    pers = df[df["model"] == "Persistence"].set_index(["run", "location"])["MAE"]
    key = list(zip(df["run"], df["location"]))
    df["MAE_persistence"] = [pers.get(k, np.nan) for k in key]
    df["skill_pct"] = (1 - df["MAE"] / df["MAE_persistence"]) * 100
    df["win"] = df["MAE"] < df["MAE_persistence"]
    return df


def _model_sort_key(m):
    return MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER)


def summary_table(res, runs, models=None, n_locations=None):
    """Bảng trung bình các tỉnh: dòng (thuật toán, độ đo), cột kịch bản."""
    res = res[res["run"].isin(runs)]
    if models:
        res = res[res["model"].isin(models)]
    rows = []
    for model in sorted(res["model"].unique(), key=_model_sort_key):
        sub = res[res["model"] == model]
        metrics = {"MAE": lambda s: s["MAE"].mean(), "RMSE": lambda s: s["RMSE"].mean(),
                   "MAE 1h": lambda s: s["MAE_h1"].mean(), "MAE 24h": lambda s: s["MAE_h24"].mean()}
        if model != "Persistence":
            metrics["Skill so với persistence (%)"] = lambda s: s["skill_pct"].mean()
            metrics["Số tỉnh thắng persistence"] = lambda s: f"{int(s['win'].sum())}/{len(s)}"
        for mname, fn in metrics.items():
            row = {"Thuật toán": model, "Độ đo": mname}
            for run in runs:
                s = sub[sub["run"] == run]
                if len(s) == 0:
                    row[run] = ""
                else:
                    v = fn(s)
                    row[run] = round(v, 2) if isinstance(v, (float, np.floating)) else v
            rows.append(row)
    tab = pd.DataFrame(rows).set_index(["Thuật toán", "Độ đo"])
    counts = res.groupby(["run", "model"]).size()
    if n_locations and (counts < n_locations).any():
        print("⚠️ Một số (kịch bản, mô hình) chưa đủ tỉnh — số liệu là trung bình tạm thời:")
        print(counts[counts < n_locations].to_string())
    return tab


def horizon_table(res, run, horizons=(1, 3, 6, 12, 18, 24)):
    sub = res[res["run"] == run]
    rows = []
    for model in sorted(sub["model"].unique(), key=_model_sort_key):
        arr = np.array(sub[sub["model"] == model]["MAE_by_h"].tolist())
        rows.append({"Thuật toán": model, **{f"{h}h": round(arr[:, h - 1].mean(), 2) for h in horizons}})
    return pd.DataFrame(rows).set_index("Thuật toán")


def location_table(res, run, metric="MAE"):
    sub = res[res["run"] == run]
    t = sub.pivot(index="location", columns="model", values=metric)
    return t[sorted(t.columns, key=_model_sort_key)].round(2)


def best_scenario_per_model(res, runs=("KB1", "KB2", "KB3", "KB4")):
    sub = res[res["run"].isin(runs) & (res["model"] != "Persistence")]
    mean = sub.groupby(["model", "run"])["MAE"].mean().unstack()
    best = mean.idxmin(axis=1)
    print("MAE trung bình theo mô hình x kịch bản:")
    print(mean.round(2).to_string())
    print("\nKịch bản tốt nhất của từng mô hình:")
    print(best.to_string())
    return best.to_dict()


def plot_examples(out_dir, run_name, models, loc, n_random=4, seed=0, save_path=None):
    """Vẽ vài cửa sổ test ngẫu nhiên và cửa sổ tệ nhất của mô hình đầu tiên."""
    import matplotlib.pyplot as plt
    preds = {}
    for m in models:
        _, _, npz = _paths(out_dir, run_name, m, loc)
        if npz.exists():
            preds[m] = np.load(npz)
    if not preds:
        print("Chưa có dự đoán nào để vẽ.")
        return
    first = next(iter(preds.values()))
    y = first["y_test"]
    ref = preds[models[0]]["pred_test"] if models[0] in preds else first["pred_test"]
    mae_w = np.abs(ref - y).mean(axis=1)
    rng = np.random.default_rng(seed)
    idxs = list(rng.choice(len(y), size=n_random, replace=False)) + [int(np.argmax(mae_w))]
    fig, axes = plt.subplots(len(idxs), 1, figsize=(10, 2.8 * len(idxs)))
    for k, (ax, i) in enumerate(zip(axes, idxs)):
        ax.plot(range(1, OUTPUT_LEN + 1), y[i], "o-", color="black", label="Thực tế")
        for m, z in preds.items():
            ax.plot(range(1, OUTPUT_LEN + 1), z["pred_test"][i], "x-", label=m, alpha=0.8)
        t = pd.to_datetime(first["times_test"][i], unit="s", utc=True)
        tag = "TỆ NHẤT" if k == len(idxs) - 1 else f"Ngẫu nhiên #{k + 1}"
        ax.set_title(f"{loc} — {tag} — dự báo từ {t:%Y-%m-%d %H:%M} UTC (MAE {models[0]} = {mae_w[i]:.1f})",
                     fontsize=9)
        ax.legend(fontsize=7)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

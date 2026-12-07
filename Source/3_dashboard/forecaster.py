"""Mô hình triển khai: Ensemble Ridge + XGBoost theo từng tỉnh, mục tiêu delta, bộ B2.

Phần 1 dùng trong NB3 (huấn luyện, xuất mô hình); phần 2 dùng trong dashboard (dự báo)."""

import pickle
import zlib
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

MODEL_VERSION = 2
FEATURE_SET = "B2"
TARGET_MODE = "delta"
# Giống XGBoost_tuned ở KB5/KB6
XGB_PARAMS = {"n_estimators": 1500, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.8,
              "colsample_bytree": 0.5, "min_child_weight": 10, "tree_method": "hist"}
EARLY_STOPPING_ROUNDS = 100
WEIGHT_RUNS = ("KB5", "KB6")
RIDGE_ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]
WEIGHT_GRID = np.linspace(0, 1, 11)
INTERVAL = (0.10, 0.90)            # khoảng dự báo 80%
WEATHER_COLS = C.WEATHER_COLS
INPUT_COLS = ["pm2_5_nowcast", "pm10_nowcast", "so2", "no2", "co", "o3", C.TARGET_COL]


# ==== PHẦN 1: HUẤN LUYỆN (NB3) ====
def _log_transform(X, log_idx):
    X = np.asarray(X, dtype=np.float64).copy()
    X[:, log_idx] = np.log1p(np.clip(X[:, log_idx], 0, None))
    return X


def _fit_ridge(Xtr, Dtr, log_idx, alpha):
    from sklearn.linear_model import Ridge
    Z = _log_transform(Xtr, log_idx)
    mean, scale = Z.mean(axis=0), Z.std(axis=0)
    scale[scale == 0] = 1.0
    m = Ridge(alpha=alpha).fit((Z - mean) / scale, Dtr)
    return {"mean": mean, "scale": scale, "coef": m.coef_.astype(np.float64),
            "intercept": np.asarray(m.intercept_, dtype=np.float64), "alpha": alpha}


def _ridge_predict(r, X, log_idx):
    Z = (_log_transform(X, log_idx) - r["mean"]) / r["scale"]
    return Z @ r["coef"].T + r["intercept"]


def _fit_xgb(Xtr, Dtr, Xva=None, Dva=None, n_trees=None, n_jobs=-1):
    """Một mô hình cho mỗi mốc; có tập kiểm định thì early stopping, không thì dùng n_trees."""
    import xgboost as xgb
    models, best = [], []
    for h in range(C.OUTPUT_LEN):
        if Xva is not None:
            m = xgb.XGBRegressor(**XGB_PARAMS, early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                                 eval_metric="mae", n_jobs=n_jobs, random_state=C.SEED)
            m.fit(Xtr, Dtr[:, h], eval_set=[(Xva, Dva[:, h])], verbose=False)
            best.append(int(m.best_iteration) + 1)
            booster = m.get_booster()[:best[-1]]
        else:
            m = xgb.XGBRegressor(**{**XGB_PARAMS, "n_estimators": int(n_trees[h])},
                                 n_jobs=n_jobs, random_state=C.SEED)
            m.fit(Xtr, Dtr[:, h])
            best.append(int(n_trees[h]))
            booster = m.get_booster()
        models.append(booster)
    return models, best


def _xgb_predict(boosters, X):
    return np.stack([b.inplace_predict(np.asarray(X, dtype=np.float32)) for b in boosters], axis=1)


def _booster_bytes(b):
    try:
        return bytes(b.save_raw(raw_format="ubj"))
    except TypeError:
        return bytes(b.save_raw())


def _decode(D, aqi_t):
    return np.clip(np.expm1(np.log1p(np.clip(aqi_t, 0, None))[:, None] + D), 0, None)


def select_weights(val_sets, grid=WEIGHT_GRID):
    """Trọng số Ridge theo từng mốc, cực tiểu MAE trên các tập kiểm định gộp."""
    pr = np.concatenate([v[0] for v in val_sets])
    px = np.concatenate([v[1] for v in val_sets])
    y = np.concatenate([v[2] for v in val_sets])
    w = np.zeros(C.OUTPUT_LEN)
    for h in range(C.OUTPUT_LEN):
        maes = [np.abs(g * pr[:, h] + (1 - g) * px[:, h] - y[:, h]).mean() for g in grid]
        w[h] = grid[int(np.argmin(maes))]
    return w


def load_validation_predictions(results_dir, location, runs=WEIGHT_RUNS):
    out = []
    stem = location.replace(" ", "_")
    for run in runs:
        fr = Path(results_dir) / run / "Ridge_tuned" / f"{stem}.npz"
        fx = Path(results_dir) / run / "XGBoost_tuned" / f"{stem}.npz"
        if fr.exists() and fx.exists():
            a, b = np.load(fr), np.load(fx)
            out.append((a["pred_val"], b["pred_val"], a["y_val"]))
    return out


def fit_location(ld, val_frac=0.15, weight_val_sets=None, extra_residuals=None, n_jobs=-1):
    """Bước A: học trên 85% đầu, chọn alpha, số cây, khoảng dự báo trên 15% cuối.
    Bước B: học lại trên toàn bộ dữ liệu."""
    X, names = ld.tabular(FEATURE_SET)
    log_idx = C._log_idx(names)
    n = len(ld)
    cut = int(n * (1 - val_frac))
    tr, va = np.arange(cut), np.arange(cut, n)
    D = np.log1p(np.clip(ld.y, 0, None)) - np.log1p(np.clip(ld.aqi_t, 0, None))[:, None]
    y_va, a_va = ld.y[va], ld.aqi_t[va]

    # Bước A
    best = None
    for alpha in RIDGE_ALPHAS:
        r = _fit_ridge(X[tr], D[tr], log_idx, alpha)
        p = _decode(_ridge_predict(r, X[va], log_idx), a_va)
        mae = np.abs(p - y_va).mean()
        if best is None or mae < best[0]:
            best = (mae, alpha, p)
    _, alpha, p_ridge = best
    boosters_a, n_trees = _fit_xgb(X[tr], D[tr], X[va], D[va], n_jobs=n_jobs)
    p_xgb = _decode(_xgb_predict(boosters_a, X[va]), a_va)

    if weight_val_sets:
        weights, weight_source = select_weights(weight_val_sets), "+".join(WEIGHT_RUNS) + " validation"
    else:
        weights, weight_source = select_weights([(p_ridge, p_xgb, y_va)]), "step A validation"
    p_ens = weights * p_ridge + (1 - weights) * p_xgb
    p_pers = np.repeat(a_va[:, None], C.OUTPUT_LEN, axis=1)

    # Khoảng dự báo: phân vị sai số trên thang log
    res = [np.log1p(y_va) - np.log1p(p_ens)]
    for yt, yp in (extra_residuals or []):
        res.append(np.log1p(np.clip(yt, 0, None)) - np.log1p(np.clip(yp, 0, None)))
    res = np.concatenate(res, axis=0)
    q_lo, q_hi = np.quantile(res, INTERVAL[0], axis=0), np.quantile(res, INTERVAL[1], axis=0)

    val_metrics = {name: {"MAE": float(np.abs(p - y_va).mean()),
                          "MAE_by_h": np.abs(p - y_va).mean(axis=0).round(3).tolist()}
                   for name, p in [("ridge", p_ridge), ("xgboost", p_xgb), ("ensemble", p_ens),
                                   ("persistence", p_pers)]}

    # Bước B
    ridge = _fit_ridge(X, D, log_idx, alpha)
    boosters, _ = _fit_xgb(X, D, n_trees=n_trees, n_jobs=n_jobs)

    times = pd.to_datetime(ld.times, utc=True)
    return {
        "model_version": MODEL_VERSION, "location": ld.location,
        "feature_set": FEATURE_SET, "target": TARGET_MODE, "use_wd": ld.use_wd,
        "feature_names": names, "log_idx": log_idx,
        "ridge": ridge, "xgb": [_booster_bytes(b) for b in boosters], "n_trees": n_trees,
        "weights": weights, "weight_source": weight_source,
        "q_lo": q_lo, "q_hi": q_hi, "interval": INTERVAL,
        "val_metrics": val_metrics, "val_from": str(times[cut]), "val_to": str(times[-1]),
        "trained_from": str(times[0]), "trained_until": str(times[-1]), "n_samples": int(n),
    }


def train_location_to_file(df_loc, results_dir, out_path, n_jobs=1):
    """Huấn luyện một tỉnh và lưu ra .pkl (chạy song song bằng joblib)."""
    t0 = time.time()
    ld = C.LocationData(df_loc, use_wd=False)
    loc = ld.location
    weight_sets = load_validation_predictions(results_dir, loc)
    bundle = fit_location(ld, weight_val_sets=weight_sets, extra_residuals=load_extra_residuals(results_dir, loc),
                          n_jobs=n_jobs)
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f, protocol=4)
    vm = bundle["val_metrics"]
    return (f"{loc:18s} {time.time() - t0:5.0f}s | alpha={bundle['ridge']['alpha']:<6} "
            f"cây XGB TB={np.mean(bundle['n_trees']):5.0f} | w_Ridge TB={bundle['weights'].mean():.2f} | "
            f"MAE 15% cuối: ensemble {vm['ensemble']['MAE']:.2f} | persistence {vm['persistence']['MAE']:.2f} | "
            f"tập trọng số: {len(weight_sets)}")


def load_extra_residuals(results_dir, location, runs=("KB5", "KB6"), model="Ensemble_LR_XGB"):
    out = []
    for run in runs:
        f = Path(results_dir) / run / model / f"{location.replace(' ', '_')}.npz"
        if f.exists():
            z = np.load(f)
            out.append((z["y_test"], z["pred_test"]))
    return out


def export_models(bundles, path):
    import xgboost, sklearn
    # Nén riêng từng booster để chỉ giải nén tỉnh đang cần
    models = {}
    for b in bundles:
        b = dict(b)
        if b.get("xgb_codec") != "zlib":
            b["xgb"], b["xgb_codec"] = [zlib.compress(x, 6) for x in b["xgb"]], "zlib"
        models[b["location"]] = b
    payload = {"model_version": MODEL_VERSION, "created_at": pd.Timestamp.utcnow().isoformat(),
               "xgboost_version": xgboost.__version__, "sklearn_version": sklearn.__version__,
               "models": models}
    with gzip.open(path, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    print(f"Đã lưu {len(bundles)} tỉnh -> {path} ({Path(path).stat().st_size / 1e6:.1f} MB)")


# ==== PHẦN 2: DỰ BÁO (dashboard) ====
_LOADED = {"payload": None, "boosters": {}}


def load_models(path):
    with gzip.open(path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("model_version") != MODEL_VERSION:
        raise ValueError("File mô hình khác phiên bản forecaster.py — hãy xuất lại mô hình.")
    _LOADED["payload"], _LOADED["boosters"] = payload, {}
    return payload


BOOSTER_CACHE_SIZE = 6     # số tỉnh giữ booster trong RAM (LRU)


def _boosters(location):
    import xgboost as xgb
    cache = _LOADED["boosters"]
    if location in cache:
        cache[location] = cache.pop(location)
        return cache[location]
    m = _LOADED["payload"]["models"][location]
    bs = []
    for raw in m["xgb"]:
        if m.get("xgb_codec") == "zlib":
            raw = zlib.decompress(raw)
        b = xgb.Booster()
        b.load_model(bytearray(raw))
        bs.append(b)
    cache[location] = bs
    while len(cache) > BOOSTER_CACHE_SIZE:
        cache.pop(next(iter(cache)))
    return bs


def build_feature_row(history, weather):
    """Trả về (x, aqi_t, anchor_time, feature_names); thiếu dữ liệu thì ném ValueError."""
    h = history[["datetime_utc"] + INPUT_COLS].copy()
    h["datetime_utc"] = pd.to_datetime(h["datetime_utc"], utc=True).dt.floor("h")
    h = h.drop_duplicates("datetime_utc", keep="last").sort_values("datetime_utc")
    valid = h.dropna(subset=[C.TARGET_COL])
    if valid.empty:
        raise ValueError("Chưa có AQI hợp lệ")
    anchor = valid["datetime_utc"].iloc[-1]

    w = weather[["datetime_utc"] + WEATHER_COLS].copy()
    w["datetime_utc"] = pd.to_datetime(w["datetime_utc"], utc=True).dt.floor("h")
    w = w.drop_duplicates("datetime_utc", keep="last")

    grid = pd.DataFrame({"datetime_utc": pd.date_range(h["datetime_utc"].iloc[0],
                                                       anchor + pd.Timedelta(hours=C.OUTPUT_LEN), freq="h")})
    df = grid.merge(h, on="datetime_utc", how="left").merge(w, on="datetime_utc", how="left")
    df = C._prepare_frame(df, use_wd=False)
    pos = int(np.where(df["datetime_utc"] == anchor)[0][0])
    tab = C._tabular_frame(df, FEATURE_SET, use_wd=False)
    row = tab.iloc[[pos]]
    missing = row.columns[row.isna().any()].tolist()
    if missing:
        weather_missing = [c for c in missing if any(c.startswith(wc) for wc in WEATHER_COLS)]
        if weather_missing:
            raise ValueError("Thiếu dữ liệu dự báo thời tiết cho 24 giờ tới")
        raise ValueError(f"Lịch sử AQI chưa đủ liên tục (thiếu {len(missing)} đặc trưng)")
    return row.to_numpy(dtype=np.float64), float(df[C.TARGET_COL].iloc[pos]), anchor, list(tab.columns)


def predict(location, history, weather):
    payload = _LOADED["payload"]
    if payload is None:
        raise RuntimeError("Chưa nạp mô hình (load_models)")
    m = payload["models"].get(location)
    if m is None:
        raise KeyError(f"Không có mô hình cho {location}")
    x, aqi_t, anchor, names = build_feature_row(history, weather)
    if names != m["feature_names"]:
        raise ValueError("Danh sách đặc trưng không khớp với mô hình — kiểm tra phiên bản common.py")
    d_r = _ridge_predict(m["ridge"], x, m["log_idx"])
    d_x = _xgb_predict(_boosters(location), x)
    # Kết hợp trên thang AQI như khi chọn trọng số
    base = np.log1p(max(aqi_t, 0.0))
    p_r = np.clip(np.expm1(base + d_r[0]), 0, None)
    p_x = np.clip(np.expm1(base + d_x[0]), 0, None)
    aqi = m["weights"] * p_r + (1 - m["weights"]) * p_x
    pred_log = np.log1p(aqi)
    return {
        "times": pd.date_range(anchor + pd.Timedelta(hours=1), periods=C.OUTPUT_LEN, freq="h"),
        "aqi": aqi,
        "lo": np.clip(np.expm1(pred_log + m["q_lo"]), 0, None),
        "hi": np.clip(np.expm1(pred_log + m["q_hi"]), 0, None),
        "anchor_time": anchor, "aqi_now": aqi_t,
        "meta": {k: m[k] for k in ["trained_until", "val_from", "val_to", "interval"]}
                | {"val_mae": {k: v["MAE"] for k, v in m["val_metrics"].items()}},
    }

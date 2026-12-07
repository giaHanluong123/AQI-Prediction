"""Nhật ký dự báo và AQI thực tế cho NB5 (thư mục đổi bằng AQI_LOG_DIR, để rỗng thì tắt)."""

import os
import threading
from pathlib import Path

import pandas as pd

LOG_DIR = os.environ.get("AQI_LOG_DIR", str(Path(__file__).parent / "logs"))
_lock = threading.Lock()
_logged_obs = set()
_logged_fc = set()


def _enabled() -> bool:
    return bool(LOG_DIR)


def _append(name: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    path = Path(LOG_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        df.to_csv(path, mode="a", header=not path.exists(), index=False)


def log_model_forecast(location: str, fc: dict) -> None:
    if not _enabled() or "error" in fc:
        return
    key = (location, fc["anchor_time"])
    if key in _logged_fc:
        return
    _logged_fc.add(key)
    n = len(fc["aqi"])
    _append("model_forecasts.csv", pd.DataFrame({
        "issued_at": pd.Timestamp.now(tz="UTC").floor("s"), "location": location,
        "anchor_time": fc["anchor_time"], "target_time": fc["times"], "h": range(1, n + 1),
        "aqi": fc["aqi"], "lo": fc["lo"], "hi": fc["hi"]}))


def log_observed(history_by_location: dict, simulated: dict) -> None:
    """Ghi các giờ AQI thực tế chưa ghi, bỏ giờ mới nhất."""
    if not _enabled():
        return
    rows = []
    for loc, df in history_by_location.items():
        if simulated.get(loc) or df is None or df.empty:
            continue
        d = df.dropna(subset=["aqi_vn_h"]).iloc[:-1]
        for t, a in zip(d["datetime_utc"], d["aqi_vn_h"]):
            if (loc, t) not in _logged_obs:
                _logged_obs.add((loc, t))
                rows.append({"location": loc, "datetime_utc": t, "aqi": a})
    _append("observed.csv", pd.DataFrame(rows))

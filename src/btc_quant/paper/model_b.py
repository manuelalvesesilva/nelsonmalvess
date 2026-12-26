from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from btc_quant.data.bars import build_bars
from btc_quant.models.features import build_feature_frame
from btc_quant.models.logistic import make_model_b


def load_snapshots(config: dict) -> pd.DataFrame:
    root = Path(config["_root"]) / config["data"]["root"] / "book"
    files = sorted(root.glob("snapshots-*.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    return frame.sort_values("collected_at").drop_duplicates("collected_at").reset_index(drop=True)


def _klines_between(config: dict, start_ms: int, end_ms: int) -> pd.DataFrame:
    base = config["data"]["rest_base"]
    symbol = config["symbol"]
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        response = requests.get(
            f"{base}/api/v3/klines",
            params={"symbol": symbol, "interval": "1s", "startTime": cursor, "endTime": end_ms, "limit": 1000},
            timeout=30,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        for item in batch:
            rows.append(
                {
                    "open_time": int(item[0]),
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": float(item[5]),
                    "close_time": int(item[6]),
                    "quote_volume": float(item[7]),
                    "trade_count": int(item[8]),
                    "taker_buy_volume": float(item[9]),
                    "taker_buy_quote_volume": float(item[10]),
                }
            )
        nxt = int(batch[-1][0]) + 1000
        if nxt <= cursor:
            break
        cursor = nxt
        if len(batch) < 1000:
            break
    return pd.DataFrame(rows)


def train_model_b(config: dict, feature_rows: pd.DataFrame | None = None) -> dict:
    snapshots = load_snapshots(config)
    min_samples = int(config["model_b"]["min_samples"])
    if len(snapshots) < min_samples:
        return {
            "trained": False,
            "reason": f"amostra de livro insuficiente: {len(snapshots)} < {min_samples}",
            "samples": int(len(snapshots)),
        }

    usable = snapshots.loc[snapshots["quality_ok"] & snapshots["mid"].notna()].copy()
    start_ms = int(usable["collected_at"].min()) - 40 * 30 * 1000
    end_ms = int(usable["collected_at"].max())
    klines = _klines_between(config, start_ms, end_ms)
    if klines.empty:
        return {"trained": False, "reason": "sem velas de 1s para alinhar ao livro", "samples": int(len(usable))}
    bars = build_bars(klines, config)
    features = build_feature_frame(bars, config, klines)
    horizon_ms = int(config["model_b"]["snapshot_horizon_seconds"]) * 1000
    usable = usable.sort_values("collected_at")
    future = usable[["collected_at", "mid"]].rename(columns={"collected_at": "future_time", "mid": "future_mid"})
    usable["target_time"] = usable["collected_at"] + horizon_ms
    aligned = pd.merge_asof(
        usable.sort_values("target_time"),
        future.sort_values("future_time"),
        left_on="target_time",
        right_on="future_time",
        direction="forward",
        tolerance=5000,
    )
    feature_cols = ["close_time", "parkinson", "roll_spread", "theilsen_slope", "zscore", "recent_return", "aggression_imbalance"]
    merged = pd.merge_asof(
        aligned.sort_values("collected_at"),
        features[feature_cols].sort_values("close_time"),
        left_on="collected_at",
        right_on="close_time",
        direction="backward",
        tolerance=30000,
    )
    merged["target_up"] = (merged["future_mid"] > merged["mid"]).astype(float)
    merged.loc[merged["future_mid"].isna(), "target_up"] = pd.NA
    # No livro ao vivo, o spread cotado substitui o Roll quando a covariância não é negativa.
    missing_roll = merged["roll_spread"].isna() & merged["spread"].notna()
    merged.loc[missing_roll, "roll_spread"] = merged.loc[missing_roll, "spread"]
    model = make_model_b(int(len(snapshots)), min_samples)
    train_frame = merged.dropna(subset=model.features + ["target_up"])
    if len(train_frame) < min_samples:
        return {
            "trained": False,
            "reason": f"linhas alinhadas insuficientes: {len(train_frame)} < {min_samples}",
            "samples": int(len(train_frame)),
        }
    model.fit(
        train_frame,
        float(config["walkforward"]["validation_fraction"]),
        int(config["risk"]["min_calibration_samples"]),
    )
    return {
        "trained": True,
        "samples": int(len(train_frame)),
        "calibrated": model.calibrated,
        "model": model,
    }

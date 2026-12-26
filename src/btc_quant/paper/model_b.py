from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from btc_quant.models.logistic import make_model_b


def load_snapshots(config: dict) -> pd.DataFrame:
    root = Path(config["_root"]) / config["data"]["root"] / "book"
    files = sorted(root.glob("snapshots-*.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    return frame.sort_values("collected_at").drop_duplicates("collected_at").reset_index(drop=True)


def train_model_b(config: dict, feature_rows: pd.DataFrame | None = None) -> dict:
    snapshots = load_snapshots(config)
    min_samples = int(config["model_b"]["min_samples"])
    if len(snapshots) < min_samples:
        return {
            "trained": False,
            "reason": f"amostra de livro insuficiente: {len(snapshots)} < {min_samples}",
            "samples": int(len(snapshots)),
        }
    if feature_rows is None:
        return {
            "trained": False,
            "reason": "snapshots suficientes, mas faltam features alinhadas de velas para treinar o Modelo B",
            "samples": int(len(snapshots)),
        }
    horizon_ms = int(config["model_b"]["snapshot_horizon_seconds"]) * 1000
    book = snapshots.loc[snapshots["quality_ok"]].copy()
    book["future_mid"] = book["mid"].shift(-horizon_ms // 1000)
    book["target_up"] = (book["future_mid"] > book["mid"]).astype(float)
    merged = pd.merge_asof(
        book.sort_values("collected_at"),
        feature_rows.sort_values("close_time"),
        left_on="collected_at",
        right_on="close_time",
        direction="backward",
    )
    model = make_model_b(len(merged), min_samples)
    model.fit(
        merged.dropna(subset=model.features + ["target_up"]),
        float(config["walkforward"]["validation_fraction"]),
        int(config["risk"]["min_calibration_samples"]),
    )
    return {
        "trained": True,
        "samples": int(len(merged)),
        "calibrated": model.calibrated,
        "model": model,
    }

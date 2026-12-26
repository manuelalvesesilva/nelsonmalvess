from __future__ import annotations

import numpy as np
import pandas as pd

from btc_quant.models.stats import parkinson, roll_spread, theil_sen_slope, zscore_vs_theilsen


def _align_roll(bars: pd.DataFrame, klines: pd.DataFrame | None, window: int) -> pd.Series:
    if klines is None or klines.empty:
        return roll_spread(bars["close"], max(10, window // 30))
    series = klines.sort_values("open_time")
    spread = roll_spread(series["close"], window)
    aligned = pd.DataFrame({"close_time": series["close_time"], "roll_spread": spread.to_numpy()})
    # A barra de 30s só pode usar velas de 1s já fechadas no seu próprio fecho.
    merged = pd.merge_asof(
        bars[["close_time"]].sort_values("close_time"),
        aligned.sort_values("close_time"),
        on="close_time",
        direction="backward",
    )
    return pd.Series(merged["roll_spread"].to_numpy(), index=bars.index)


def build_feature_frame(bars: pd.DataFrame, config: dict, klines: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = bars.sort_values("open_time").reset_index(drop=True).copy()
    windows = config["windows"]
    log_close = np.log(frame["close"].where(frame["close"] > 0))
    frame["parkinson"] = parkinson(frame["high"], frame["low"], int(windows["parkinson"]))
    frame["roll_spread"] = _align_roll(frame, klines, int(windows["roll"]))
    frame["theilsen_slope"] = theil_sen_slope(log_close, int(windows["theilsen"]))
    zframe = zscore_vs_theilsen(log_close, frame["theilsen_slope"], int(windows["zscore"]))
    frame["zscore"] = zframe["zscore"]
    frame["trend_state"] = zframe["trend_state"]
    frame["recent_return"] = log_close.diff()
    denom = frame["agg_buy_qty"] + frame["agg_sell_qty"]
    frame["aggression_imbalance"] = np.where(denom > 0, (frame["agg_buy_qty"] - frame["agg_sell_qty"]) / denom, np.nan)
    frame["half_spread"] = frame["roll_spread"] / 2.0

    delay = int(config["execution_delay_bars"])
    horizon = int(config["horizon_bars"])
    # Decisão no fecho de t. Execução no fecho de t+delay. Resultado no fecho de t+delay+horizon.
    entry = frame["close"].shift(-delay)
    exit_ = frame["close"].shift(-(delay + horizon))
    frame["forward_return"] = np.log(exit_ / entry)
    frame["target_up"] = (frame["forward_return"] > 0).astype("float")
    frame.loc[frame["forward_return"].isna(), "target_up"] = np.nan

    feature_cols = [
        "parkinson",
        "roll_spread",
        "theilsen_slope",
        "zscore",
        "recent_return",
        "aggression_imbalance",
    ]
    frame["features_ok"] = frame[feature_cols].notna().all(axis=1) & frame["quality_ok"] & frame["trend_state"].ne("invalid")
    return frame


def label_available_index(decision_index: int, config: dict) -> int:
    return decision_index + int(config["execution_delay_bars"]) + int(config["horizon_bars"])

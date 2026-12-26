from __future__ import annotations

import numpy as np
import pandas as pd


def parkinson(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    ratio = np.log(high / low)
    variance = (ratio.pow(2)).rolling(window, min_periods=window).mean() / (4.0 * np.log(2.0))
    vol = np.sqrt(variance)
    valid = high.gt(0) & low.gt(0) & high.ge(low)
    window_ok = valid.rolling(window, min_periods=window).sum().eq(window)
    return vol.where(window_ok)


def roll_spread(prices: pd.Series, window: int) -> pd.Series:
    delta = prices.diff()
    cov = delta.rolling(window, min_periods=window).cov(delta.shift(1))
    spread = 2.0 * np.sqrt((-cov).clip(lower=0))
    # Covariância não negativa, ou negativa só por ruído numérico, invalida o Roll.
    scale = prices.abs().rolling(window, min_periods=window).mean().clip(lower=1.0)
    meaningful = cov < -(1e-12 * scale)
    return spread.where(meaningful)


def _theil_sen_window(values: np.ndarray) -> float:
    n = len(values)
    slopes = []
    for i in range(n - 1):
        dy = values[i + 1 :] - values[i]
        dx = np.arange(1, n - i)
        slopes.append(dy / dx)
    return float(np.median(np.concatenate(slopes)))


def theil_sen_slope(log_price: pd.Series, window: int) -> pd.Series:
    values = log_price.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return pd.Series(out, index=log_price.index)
    views = np.lib.stride_tricks.sliding_window_view(values, window)
    left, right = np.triu_indices(window, k=1)
    denom = (right - left).astype("float64")
    chunk = 8000
    for start in range(0, len(views), chunk):
        block = views[start : start + chunk]
        finite = np.isfinite(block).all(axis=1)
        slopes = (block[:, right] - block[:, left]) / denom
        medians = np.median(slopes, axis=1)
        target = out[start + window - 1 : start + window - 1 + len(block)]
        target[finite] = medians[finite]
    return pd.Series(out, index=log_price.index)


def zscore_vs_theilsen(log_price: pd.Series, slope: pd.Series, window: int) -> pd.DataFrame:
    values = log_price.to_numpy(dtype="float64")
    slopes = slope.to_numpy(dtype="float64")
    z = np.full(len(values), np.nan)
    state = np.array(["invalid"] * len(values), dtype=object)
    x = np.arange(window, dtype="float64")
    for idx in range(window - 1, len(values)):
        window_values = values[idx - window + 1 : idx + 1]
        beta = slopes[idx]
        if not np.isfinite(window_values).all() or not np.isfinite(beta):
            continue
        intercept = float(np.median(window_values - beta * x))
        fitted = intercept + beta * x
        resid = window_values - fitted
        mad = float(np.median(np.abs(resid - np.median(resid))))
        if mad <= 0:
            continue
        z[idx] = resid[-1] / (1.4826 * mad)
        if beta > 0 and resid[-1] < 0:
            state[idx] = "deterioration" if z[idx] < 0 else "continuation"
        elif beta < 0 and resid[-1] > 0:
            state[idx] = "deterioration"
        else:
            state[idx] = "continuation"
    return pd.DataFrame({"zscore": z, "trend_state": state}, index=log_price.index)


def queue_imbalance(bid_qty: float, ask_qty: float) -> float | None:
    denom = bid_qty + ask_qty
    if denom <= 0:
        return None
    return (bid_qty - ask_qty) / denom

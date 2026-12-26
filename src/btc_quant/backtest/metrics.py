from __future__ import annotations

import numpy as np
import pandas as pd

from btc_quant.models.risk import expected_shortfall


def summarize(equity: pd.Series, trades: pd.DataFrame, bars_in_market: int, total_bars: int) -> dict:
    equity = equity.astype("float64")
    rets = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    peak = equity.cummax()
    drawdown = (equity / peak - 1.0).min() if len(equity) else 0.0
    pnl = float(equity.iloc[-1] - equity.iloc[0]) if len(equity) else 0.0
    if trades.empty:
        hit = None
        profit_factor = None
        turnover = 0.0
        n_trades = 0
    else:
        closed = trades.loc[trades["side"] == "sell", "pnl"]
        n_trades = int(len(closed))
        hit = float((closed > 0).mean()) if n_trades else None
        gains = closed[closed > 0].sum()
        losses = -closed[closed < 0].sum()
        profit_factor = float(gains / losses) if losses > 0 else None
        turnover = float(trades["notional"].sum())
    return {
        "pnl": pnl,
        "end_equity": float(equity.iloc[-1]) if len(equity) else None,
        "max_drawdown": float(drawdown) if drawdown == drawdown else None,
        "hit_rate": hit,
        "profit_factor": profit_factor,
        "trades": n_trades,
        "turnover": turnover,
        "time_in_market": float(bars_in_market / total_bars) if total_bars else 0.0,
        "expected_shortfall_95": expected_shortfall(rets.to_numpy(), 0.05),
        "bars": int(total_bars),
    }


def classify_regime(bars: pd.DataFrame) -> pd.Series:
    day = pd.to_datetime(bars["open_time"], unit="ms", utc=True).dt.floor("D")
    daily = bars.groupby(day)["close"].agg(["first", "last"])
    daily_ret = np.log(daily["last"] / daily["first"])
    vol = bars.groupby(day)["parkinson"].median()
    vol_cut = vol.quantile(0.9)
    labels = []
    for stamp, ret in daily_ret.items():
        if pd.notna(vol.loc[stamp]) and vol.loc[stamp] >= vol_cut:
            labels.append("volatilidade_extrema")
        elif ret > 0.01:
            labels.append("alta")
        elif ret < -0.01:
            labels.append("queda")
        else:
            labels.append("lateral")
    mapping = dict(zip(daily_ret.index, labels))
    return day.map(mapping)

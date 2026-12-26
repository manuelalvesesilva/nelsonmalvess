from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from btc_quant.models.risk import AdaptiveThreshold, expected_shortfall, expected_value, fractional_kelly


@dataclass
class Portfolio:
    cash: float
    btc: float = 0.0
    day: str | None = None
    day_start_equity: float | None = None
    halted: bool = False

    def equity(self, price: float) -> float:
        return self.cash + self.btc * price


@dataclass
class EngineState:
    threshold: AdaptiveThreshold
    outcomes: deque = field(default_factory=lambda: deque(maxlen=480))
    hits: deque = field(default_factory=lambda: deque(maxlen=120))
    strategy_returns: deque = field(default_factory=lambda: deque(maxlen=480))


@dataclass
class Decision:
    action: str
    size_frac: float
    reason: str
    p_up: float | None
    ev: float | None
    threshold: float
    cost: float


def round_trip_cost(config: dict, half_spread_frac: float | None) -> float:
    fee = float(config["costs"]["taker_fee_bps"]) / 10000.0
    slip = float(config["costs"]["slippage_bps"]) / 10000.0
    if half_spread_frac is None or not np.isfinite(half_spread_frac) or half_spread_frac < 0:
        half = float(config["costs"]["fallback_half_spread_bps"]) / 10000.0
    else:
        half = float(half_spread_frac)
    return 2.0 * (fee + slip + half)


def decide(
    row: dict,
    state: EngineState,
    portfolio: Portfolio,
    config: dict,
    p_up: float | None,
    calibrated: bool,
    price: float,
) -> Decision:
    threshold_cfg = config["threshold"]
    deterioration = row.get("trend_state") == "deterioration" and abs(float(row.get("zscore") or 0)) >= float(
        threshold_cfg["deterioration_z"]
    )
    hit_rate = float(np.mean(state.hits)) if state.hits else None
    extreme = bool(row.get("extreme_vol"))
    threshold = state.threshold.update(
        row.get("parkinson"),
        bool(row.get("features_ok")),
        hit_rate,
        extreme,
        deterioration,
    )
    half = row.get("half_spread")
    if half is not None and price > 0 and np.isfinite(half):
        half_frac = float(half) / price if half > 0.01 else float(half)
        # roll_spread está em unidades de preço; half_spread também.
        if half > 1:
            half_frac = float(half) / price
        else:
            half_frac = float(half) / price if price else None
    else:
        half_frac = None
    # half_spread guardado como metade do spread de Roll, em preço.
    if row.get("roll_spread") is not None and np.isfinite(row.get("roll_spread")) and price > 0:
        half_frac = (float(row["roll_spread"]) / 2.0) / price
    cost = round_trip_cost(config, half_frac)

    if not row.get("quality_ok") or not row.get("features_ok") or p_up is None or not np.isfinite(p_up):
        return Decision("hold", 0.0, "invalid_input", p_up, None, threshold, cost)

    outcomes = np.array(state.outcomes, dtype="float64")
    wins = outcomes[outcomes > 0]
    losses = -outcomes[outcomes < 0]
    if len(wins) < 5 or len(losses) < 5 or len(outcomes) < int(config["risk"]["min_outcomes"]):
        if portfolio.btc > 0 and p_up < 0.5:
            return Decision("sell", 1.0, "exit_without_edge_estimate", p_up, None, threshold, cost)
        return Decision("hold", 0.0, "insufficient_outcomes", p_up, None, threshold, cost)

    avg_win = float(wins.mean())
    avg_loss = float(losses.mean())
    ev = expected_value(float(p_up), avg_win, avg_loss, cost)
    returns = np.array(state.strategy_returns, dtype="float64")
    es95 = expected_shortfall(returns, float(config["risk"]["es_alpha_95"]))
    es99 = expected_shortfall(returns, float(config["risk"]["es_alpha_99"]))
    budget = float(config["risk"]["es_budget"])
    if es95 is not None and es95 > budget:
        if portfolio.btc > 0:
            return Decision("sell", 1.0, "es_budget", p_up, ev, threshold, cost)
        return Decision("hold", 0.0, "es_budget", p_up, ev, threshold, cost)
    if es99 is not None and es99 > budget * 1.5:
        if portfolio.btc > 0:
            return Decision("sell", 1.0, "es_budget", p_up, ev, threshold, cost)
        return Decision("hold", 0.0, "es_budget", p_up, ev, threshold, cost)

    equity = portfolio.equity(price)
    if portfolio.day_start_equity:
        day_loss = (portfolio.day_start_equity - equity) / portfolio.day_start_equity
        if day_loss >= float(config["risk"]["max_daily_loss_frac"]):
            portfolio.halted = True
    if portfolio.halted:
        if portfolio.btc > 0:
            return Decision("sell", 1.0, "daily_loss_halt", p_up, ev, threshold, cost)
        return Decision("hold", 0.0, "daily_loss_halt", p_up, ev, threshold, cost)

    size = fractional_kelly(
        float(p_up),
        avg_win,
        avg_loss,
        float(config["risk"]["kelly_fraction"]),
        float(config["risk"]["max_position_frac"]),
        calibrated,
        len(outcomes),
        int(config["risk"]["min_outcomes"]),
    )
    size = min(size, float(config["risk"]["max_exposure"]))

    if portfolio.btc > 0 and (p_up < 0.5 or (ev is not None and ev <= 0) or deterioration):
        return Decision("sell", 1.0, "exit", p_up, ev, threshold, cost)
    if portfolio.btc == 0 and p_up >= 0.5 and ev is not None and ev > threshold and size > 0 and not deterioration:
        return Decision("buy", size, "edge", p_up, ev, threshold, cost)
    return Decision("hold", 0.0, "no_edge", p_up, ev, threshold, cost)

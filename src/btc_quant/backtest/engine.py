from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_quant.engine.decision import EngineState, Portfolio, decide
from btc_quant.models.features import build_feature_frame, label_available_index
from btc_quant.models.logistic import ProbabilityModel, make_model_a
from btc_quant.models.risk import AdaptiveThreshold
from btc_quant.backtest.metrics import classify_regime, summarize


@dataclass
class Fill:
    time: int
    side: str
    price: float
    qty: float
    notional: float
    fee: float
    pnl: float


def _half_spread_price(row: pd.Series, config: dict) -> float:
    if pd.notna(row.get("roll_spread")) and row["roll_spread"] > 0:
        return float(row["roll_spread"]) / 2.0
    return float(row["close"]) * float(config["costs"]["fallback_half_spread_bps"]) / 10000.0


def execute(portfolio: Portfolio, side: str, size_frac: float, price: float, half_spread: float, config: dict) -> Fill | None:
    fee_rate = float(config["costs"]["taker_fee_bps"]) / 10000.0
    slip = float(config["costs"]["slippage_bps"]) / 10000.0
    if side == "buy":
        fill_price = price + half_spread + price * slip
        equity = portfolio.equity(price)
        budget = min(portfolio.cash, equity * size_frac)
        if budget <= 0 or fill_price <= 0:
            return None
        qty = budget / (fill_price * (1.0 + fee_rate))
        notional = qty * fill_price
        fee = notional * fee_rate
        portfolio.cash -= notional + fee
        portfolio.btc += qty
        return Fill(0, "buy", fill_price, qty, notional, fee, 0.0)
    if side == "sell" and portfolio.btc > 0:
        fill_price = max(price - half_spread - price * slip, 0.0)
        qty = portfolio.btc
        notional = qty * fill_price
        fee = notional * fee_rate
        # PnL aproximado contra o custo médio implícito: equity antes menos depois é tratado fora.
        portfolio.cash += notional - fee
        portfolio.btc = 0.0
        return Fill(0, "sell", fill_price, qty, notional, fee, 0.0)
    return None


def simulate(
    features: pd.DataFrame,
    probabilities: np.ndarray,
    config: dict,
    calibrated: bool,
    start: int,
    end: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    delay = int(config["execution_delay_bars"])
    horizon = int(config["horizon_bars"])
    portfolio = Portfolio(cash=float(config["paper"]["initial_cash"]))
    state = EngineState(threshold=AdaptiveThreshold(config))
    state.outcomes = __import__("collections").deque(maxlen=int(config["windows"]["outcome"]))
    state.hits = __import__("collections").deque(maxlen=int(config["windows"]["hit_rate"]))
    state.strategy_returns = __import__("collections").deque(maxlen=int(config["windows"]["outcome"]))

    equity_rows = []
    trades = []
    pending: list[tuple[int, str, float]] = []
    open_cost = None
    in_market = 0
    last_equity = portfolio.cash

    for i in range(start, end):
        row = features.iloc[i]
        price = float(row["close"])
        day = pd.to_datetime(int(row["open_time"]), unit="ms", utc=True).strftime("%Y-%m-%d")
        if portfolio.day != day:
            portfolio.day = day
            portfolio.day_start_equity = portfolio.equity(price)
            portfolio.halted = False

        # Resultados que já maturaram: decisão em j, saída em j+delay+horizon == i.
        matured = i - delay - horizon
        if matured >= start and pd.notna(features.iloc[matured]["forward_return"]):
            realized = float(features.iloc[matured]["forward_return"])
            state.outcomes.append(realized)
            predicted_up = probabilities[matured] >= 0.5
            state.hits.append(1.0 if predicted_up == (realized > 0) else 0.0)

        # Executa ordens decididas `delay` barras antes, ao preço desta barra.
        still_pending = []
        for decision_index, side, size in pending:
            if i == decision_index + delay:
                half = _half_spread_price(features.iloc[i], config)
                before = portfolio.equity(price)
                fill = execute(portfolio, side, size, price, half, config)
                if fill is not None:
                    fill.time = int(features.iloc[i]["open_time"])
                    if side == "buy":
                        open_cost = before
                    elif side == "sell" and open_cost is not None:
                        fill.pnl = portfolio.equity(price) - open_cost
                        open_cost = None
                    trades.append(fill.__dict__)
            else:
                still_pending.append((decision_index, side, size))
        pending = still_pending

        p_up = float(probabilities[i]) if np.isfinite(probabilities[i]) else None
        decision = decide(row.to_dict(), state, portfolio, config, p_up, calibrated, price)
        if decision.action in {"buy", "sell"} and i + delay < end:
            pending.append((i, decision.action, decision.size_frac))

        equity = portfolio.equity(price)
        if last_equity > 0:
            state.strategy_returns.append(equity / last_equity - 1.0)
        last_equity = equity
        if portfolio.btc > 0:
            in_market += 1
        equity_rows.append(
            {
                "open_time": int(row["open_time"]),
                "equity": equity,
                "action": decision.action,
                "reason": decision.reason,
                "p_up": decision.p_up,
                "ev": decision.ev,
                "threshold": decision.threshold,
            }
        )

    equity_frame = pd.DataFrame(equity_rows)
    trade_frame = pd.DataFrame(trades)
    summary = summarize(equity_frame["equity"], trade_frame, in_market, max(0, end - start))
    return equity_frame, trade_frame, summary


def walk_forward(features: pd.DataFrame, config: dict) -> dict:
    bars_per_day = int(24 * 3600 / int(config["bar_seconds"]))
    min_train = int(config["walkforward"]["min_train_days"]) * bars_per_day
    test_size = int(config["walkforward"]["test_days"]) * bars_per_day
    embargo = int(config["execution_delay_bars"]) + int(config["horizon_bars"])
    n = len(features)
    if n <= min_train + embargo + bars_per_day:
        raise ValueError(f"Histórico curto para walk-forward: {n} barras")

    probabilities = np.full(n, np.nan)
    fold_reports = []
    cursor = min_train
    fold = 0
    while cursor < n:
        test_end = min(n, cursor + test_size)
        train_end = cursor - embargo
        train = features.iloc[:train_end]
        model = make_model_a()
        model.fit(
            train,
            float(config["walkforward"]["validation_fraction"]),
            int(config["risk"]["min_calibration_samples"]),
        )
        test_slice = features.iloc[cursor:test_end]
        usable = test_slice[model.features].notna().all(axis=1).to_numpy()
        preds = np.full(len(test_slice), np.nan)
        if usable.any():
            preds[usable] = model.predict_proba(test_slice.loc[usable])
        probabilities[cursor:test_end] = preds
        equity, trades, summary = simulate(
            features,
            probabilities,
            config,
            calibrated=model.calibrated,
            start=cursor,
            end=test_end,
        )
        summary["fold"] = fold
        summary["calibrated"] = model.calibrated
        summary["train_rows"] = int(train_end)
        summary["test_start"] = int(features.iloc[cursor]["open_time"])
        summary["test_end"] = int(features.iloc[test_end - 1]["open_time"])
        fold_reports.append(summary)
        print(
            f"fold {fold} test_bars={test_end - cursor} pnl={summary['pnl']:.2f} trades={summary['trades']} calibrated={model.calibrated}",
            flush=True,
        )
        cursor = test_end
        fold += 1

    # Simulação contínua fora da amostra, com probabilidades já previstas fold a fold.
    first_test = min_train
    oos_prob = probabilities.copy()
    equity, trades, summary = simulate(
        features,
        oos_prob,
        config,
        calibrated=True,
        start=first_test,
        end=n,
    )
    regimes = classify_regime(features.iloc[first_test:].reset_index(drop=True))
    equity = equity.copy()
    equity["regime"] = regimes.to_numpy()[: len(equity)]
    regime_report = {}
    for name, group in equity.groupby("regime"):
        regime_report[str(name)] = {
            "bars": int(len(group)),
            "pnl": float(group["equity"].iloc[-1] - group["equity"].iloc[0]) if len(group) else 0.0,
            "holds": int((group["action"] == "hold").sum()),
        }
    summary["regime"] = regime_report
    summary["folds"] = fold_reports
    summary["oos_start_index"] = first_test
    return {"summary": summary, "equity": equity, "trades": trades, "probabilities": probabilities}


def prepare_features(bars: pd.DataFrame, klines: pd.DataFrame | None, config: dict) -> pd.DataFrame:
    features = build_feature_frame(bars, config, klines)
    vol_cut = features["parkinson"].quantile(0.9)
    features["extreme_vol"] = features["parkinson"] >= vol_cut
    return features

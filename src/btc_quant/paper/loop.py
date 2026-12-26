from __future__ import annotations

import asyncio
import json
import pickle
import time
from pathlib import Path

import pandas as pd
import websockets

from btc_quant.backtest.engine import execute
from btc_quant.data.bars import aggregate_klines
from btc_quant.data.book import LocalOrderBook, synchronize
from btc_quant.data.collector import fetch_snapshot
import requests
from btc_quant.data.quality import assess_bars, assess_book_snapshot
from btc_quant.engine.decision import EngineState, Portfolio, decide
from btc_quant.models.features import build_feature_frame
from btc_quant.models.risk import AdaptiveThreshold


def _load_model(config: dict):
    path = Path(config["_root"]) / "artifacts" / "model_a.pkl"
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


async def run_paper(config: dict, seconds: float = 90) -> Path:
    model = _load_model(config)
    symbol = config["symbol"].lower()
    ws_base = config["data"]["ws_base"]
    streams = f"{symbol}@depth@100ms/{symbol}@kline_1s"
    url = f"{ws_base}/stream?streams={streams}"
    book = LocalOrderBook()
    klines: list[dict] = []
    decisions: list[dict] = []
    klines.extend(_bootstrap_klines(config))
    portfolio = Portfolio(cash=float(config["paper"]["initial_cash"]))
    state = EngineState(threshold=AdaptiveThreshold(config))
    deadline = time.time() + seconds
    out = Path(config["_root"]) / "artifacts" / "paper_decisions.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    async with websockets.connect(url, ping_interval=20, max_size=2**23) as ws:
        buffer = []
        sync_until = time.time() + 1.0
        while time.time() < sync_until:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            payload = message.get("data", message)
            if payload.get("e") == "depthUpdate":
                buffer.append(payload)
        snapshot = await asyncio.to_thread(fetch_snapshot, config)
        synchronize(book, buffer, snapshot)
        next_decision = time.time() + int(config["bar_seconds"])

        while time.time() < deadline:
            timeout = max(0.1, min(1.0, deadline - time.time()))
            try:
                message = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))
            except asyncio.TimeoutError:
                message = None
            if message:
                payload = message.get("data", message)
                if payload.get("e") == "depthUpdate":
                    if book.apply_diff(payload) == "gap":
                        snapshot = await asyncio.to_thread(fetch_snapshot, config)
                        book.load_snapshot(snapshot)
                        book.event_time = int(payload.get("E", 0))
                elif payload.get("e") == "kline" and payload["k"].get("x"):
                    k = payload["k"]
                    klines.append(
                        {
                            "open_time": int(k["t"]),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": int(k["T"]),
                            "quote_volume": float(k["q"]),
                            "trade_count": int(k["n"]),
                            "taker_buy_volume": float(k["V"]),
                            "taker_buy_quote_volume": float(k["Q"]),
                        }
                    )

            if time.time() < next_decision:
                continue
            next_decision += int(config["bar_seconds"])
            now_ms = int(time.time() * 1000)
            snap = book.snapshot()
            book_ok, book_reason = assess_book_snapshot(snap, config, now_ms)
            action = "hold"
            reason = "warming_up"
            p_up = None
            if len(klines) >= int(config["windows"]["parkinson"]) * int(config["bar_seconds"]):
                bars = assess_bars(aggregate_klines(pd.DataFrame(klines), int(config["bar_seconds"])), config)
                features = build_feature_frame(bars, config, pd.DataFrame(klines))
                row = features.iloc[-1].to_dict()
                if not book_ok:
                    row["quality_ok"] = False
                    row["features_ok"] = False
                    reason = book_reason
                if model is not None and row.get("features_ok"):
                    frame = pd.DataFrame([row])
                    p_up = float(model.predict_proba(frame)[0])
                price = float(row["close"])
                decision = decide(row, state, portfolio, config, p_up, bool(model and model.calibrated), price)
                action = decision.action
                reason = decision.reason
                half = None
                if snap.get("best_bid") and snap.get("best_ask"):
                    half = (snap["best_ask"] - snap["best_bid"]) / 2.0
                if action in {"buy", "sell"} and half is not None and book_ok:
                    fill = execute(portfolio, action, decision.size_frac, snap["mid"], half, config)
                    if fill is None:
                        action = "hold"
                        reason = "fill_rejected"
                elif action in {"buy", "sell"}:
                    action = "hold"
                    reason = "book_unavailable"
            decisions.append(
                {
                    "time": now_ms,
                    "action": action,
                    "reason": reason,
                    "p_up": p_up,
                    "book_ok": book_ok,
                    "mid": snap.get("mid"),
                    "equity": portfolio.equity(snap["mid"] or 0.0),
                    "model_loaded": model is not None,
                }
            )
            print(f"paper action={action} reason={reason} book_ok={book_ok}", flush=True)

    pd.DataFrame(decisions).to_parquet(out, index=False)
    return out


def _bootstrap_klines(config: dict) -> list[dict]:
    """Carrega velas de 1s já fechadas para as janelas dos modelos."""
    base = config["data"]["rest_base"]
    symbol = config["symbol"]
    need = int(config["windows"]["parkinson"]) * int(config["bar_seconds"]) + 120
    rows: list[dict] = []
    end_time = None
    while len(rows) < need:
        params = {"symbol": symbol, "interval": "1s", "limit": 1000}
        if end_time is not None:
            params["endTime"] = end_time
        response = requests.get(f"{base}/api/v3/klines", params=params, timeout=30)
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        parsed = []
        for item in batch:
            parsed.append(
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
        rows = parsed + rows
        end_time = int(batch[0][0]) - 1
        if len(batch) < 1000:
            break
    # Remove duplicados preservando a ordem temporal.
    unique = {row["open_time"]: row for row in rows}
    ordered = [unique[key] for key in sorted(unique)]
    return ordered[-need:]


def paper_session(config: dict, seconds: float = 90) -> Path:
    return asyncio.run(run_paper(config, seconds=seconds))

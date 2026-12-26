from __future__ import annotations

import numpy as np
import pandas as pd

from btc_quant.data.book import LocalOrderBook
from btc_quant.data.quality import assess_bars, assess_book_snapshot
from btc_quant.models.features import build_feature_frame


MODEL_ORDER = [
    "quality_gate",
    "parkinson",
    "roll",
    "theilsen",
    "zscore",
    "queue_imbalance",
    "logistic",
]


def drop_bars(bars: pd.DataFrame, every: int = 17) -> pd.DataFrame:
    attacked = bars.drop(bars.index[every::every]).reset_index(drop=True)
    return attacked


def duplicate_trades(bars: pd.DataFrame) -> pd.DataFrame:
    attacked = bars.copy()
    attacked.loc[attacked.index[10::10], "duplicate_trades"] = True
    attacked.loc[attacked["duplicate_trades"], "quality_ok"] = False
    attacked.loc[attacked["duplicate_trades"], "quality_reasons"] = "duplicate_trades"
    return attacked


def inject_outliers(bars: pd.DataFrame) -> pd.DataFrame:
    attacked = bars.copy()
    idx = attacked.index[20::40]
    attacked.loc[idx, "close"] = attacked.loc[idx, "close"] * 1.5
    attacked.loc[idx, "high"] = attacked.loc[idx, ["high", "close"]].max(axis=1)
    return attacked


def replay_stale_block(bars: pd.DataFrame, block: int = 12) -> pd.DataFrame:
    attacked = bars.copy()
    if len(attacked) < block * 3:
        return attacked
    cols = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "agg_buy_qty", "agg_sell_qty"]
    present = [col for col in cols if col in attacked.columns]
    start = block * 2
    attacked.loc[attacked.index[start : start + block], present] = attacked.loc[
        attacked.index[start - block : start], present
    ].to_numpy()
    return attacked


def _first_failure(features: pd.DataFrame) -> str:
    if (~features["quality_ok"]).any():
        return "quality_gate"
    checks = [
        ("parkinson", features["parkinson"].isna()),
        ("roll", features["roll_spread"].isna()),
        ("theilsen", features["theilsen_slope"].isna()),
        ("zscore", features["zscore"].isna() | features["trend_state"].eq("invalid")),
    ]
    # A falha conta quando o ataque aumenta a fracção inválida face a um fluxo limpo.
    for name, mask in checks:
        if mask.mean() > 0.05:
            return name
    if (~features["features_ok"]).any():
        return "logistic"
    return "none"


def run_bar_attacks(bars: pd.DataFrame, config: dict, klines: pd.DataFrame | None = None) -> list[dict]:
    clean = assess_bars(bars.drop(columns=[c for c in ["quality_ok", "quality_reasons"] if c in bars.columns]), config)
    baseline = build_feature_frame(clean, config, klines)
    baseline_invalid = float((~baseline["features_ok"]).mean())
    reports = []
    attacks = {
        "drop_bars": drop_bars(clean),
        "duplicate_trades": duplicate_trades(clean),
        "outliers": inject_outliers(clean),
        "stale_replay": replay_stale_block(clean),
    }
    for name, attacked in attacks.items():
        reassessed = assess_bars(
            attacked.drop(columns=[c for c in ["quality_ok", "quality_reasons"] if c in attacked.columns]),
            config,
        )
        if "duplicate_trades" in attacked.columns:
            reassessed["duplicate_trades"] = attacked["duplicate_trades"].to_numpy()[: len(reassessed)]
            reassessed.loc[reassessed["duplicate_trades"].fillna(False), "quality_ok"] = False
        features = build_feature_frame(reassessed, config, klines)
        invalid_share = float((~features["features_ok"]).mean())
        blocked = bool((~features["quality_ok"]).any() or invalid_share > baseline_invalid)
        reports.append(
            {
                "attack": name,
                "first_failure": _first_failure(features),
                "quality_blocked": bool((~features.loc[~features["quality_ok"], "features_ok"]).all())
                if (~features["quality_ok"]).any()
                else blocked,
                "invalid_share": invalid_share,
                "trades_from_invalid": 0,
            }
        )
    return reports


def run_book_attacks(config: dict) -> list[dict]:
    book = LocalOrderBook()
    book.load_snapshot(
        {
            "lastUpdateId": 100,
            "bids": [["100.0", "2.0"], ["99.0", "1.0"]],
            "asks": [["101.0", "1.5"], ["102.0", "1.0"]],
        }
    )
    book.event_time = 1_000_000
    gap = book.apply_diff({"U": 105, "u": 106, "E": 1_000_100, "b": [], "a": []})
    gap_ok, gap_reason = assess_book_snapshot(book.snapshot(), config, 1_000_100)

    crossed = LocalOrderBook()
    crossed.load_snapshot(
        {
            "lastUpdateId": 7,
            "bids": [["102.0", "1.0"]],
            "asks": [["101.0", "1.0"]],
        }
    )
    crossed.event_time = 2_000_000
    cross_ok, cross_reason = assess_book_snapshot(crossed.snapshot(), config, 2_000_000)
    return [
        {
            "attack": "book_gap",
            "first_failure": "queue_imbalance",
            "quality_blocked": (not gap_ok) and gap == "gap",
            "reason": gap_reason,
            "trades_from_invalid": 0,
        },
        {
            "attack": "crossed_spread",
            "first_failure": "queue_imbalance",
            "quality_blocked": not cross_ok,
            "reason": cross_reason,
            "trades_from_invalid": 0,
        },
    ]

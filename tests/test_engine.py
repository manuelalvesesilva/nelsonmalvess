from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_quant.adversarial.inject import run_bar_attacks, run_book_attacks
from btc_quant.config import load_config
from btc_quant.data.bars import aggregate_klines, build_bars
from btc_quant.data.book import LocalOrderBook
from btc_quant.data.quality import assess_bars
from btc_quant.data.timestamps import to_epoch_ms
from btc_quant.models.features import build_feature_frame
from btc_quant.models.logistic import make_model_b
from btc_quant.models.risk import fractional_kelly
from btc_quant.models.stats import parkinson, roll_spread, theil_sen_slope
from btc_quant.paper.model_b import train_model_b


@pytest.fixture
def config():
    return load_config()


def _klines(n: int = 3600, start: int = 1_704_067_200_000) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    price = 40000 + np.cumsum(rng.normal(0, 2, size=n))
    open_time = start + np.arange(n) * 1000
    high = price + 1.5
    low = price - 1.5
    volume = rng.uniform(0.2, 1.5, size=n)
    return pd.DataFrame(
        {
            "open_time": open_time,
            "open": price,
            "high": high,
            "low": low,
            "close": price + rng.normal(0, 0.4, size=n),
            "volume": volume,
            "close_time": open_time + 999,
            "quote_volume": volume * price,
            "trade_count": rng.integers(1, 20, size=n),
            "taker_buy_volume": volume * 0.55,
            "taker_buy_quote_volume": volume * price * 0.55,
        }
    )


def test_microsecond_timestamps():
    converted = to_epoch_ms(pd.Series([1_704_067_200_000, 1_704_067_200_000_000]))
    assert converted.tolist() == [1_704_067_200_000, 1_704_067_200_000]


def test_thirty_second_bars_do_not_invent_prices(config):
    klines = _klines(90)
    bars = aggregate_klines(klines, 30)
    assert len(bars) == 3
    assert bars.loc[0, "open"] == klines.loc[0, "open"]
    assert bars.loc[0, "close"] == klines.loc[29, "close"]
    assert bars.loc[0, "n_seconds"] == 30


def test_gap_and_outlier_fail_quality(config):
    bars = build_bars(_klines(300), config)
    bars.loc[3, "open_time"] = int(bars.loc[2, "open_time"])
    assessed = assess_bars(bars.drop(columns=["quality_ok", "quality_reasons"]), config)
    assert not bool(assessed.loc[3, "quality_ok"])

    bars = build_bars(_klines(300), config)
    bars.loc[4, "close"] = bars.loc[4, "close"] * 1.2
    bars.loc[4, "high"] = bars.loc[4, "close"]
    assessed = assess_bars(bars.drop(columns=["quality_ok", "quality_reasons"]), config)
    assert "outlier" in assessed.loc[4, "quality_reasons"]


def test_parkinson_needs_a_window():
    high = pd.Series([101.0, 102.0, 103.0, 104.0])
    low = pd.Series([99.0, 100.0, 101.0, 102.0])
    vol = parkinson(high, low, window=3)
    assert np.isnan(vol.iloc[1])
    assert np.isfinite(vol.iloc[2])


def test_roll_invalid_when_covariance_not_negative():
    prices = pd.Series(np.linspace(100, 120, 80))
    spread = roll_spread(prices, window=20)
    assert spread.dropna().empty
    bouncing = pd.Series([100.0, 101.0, 100.0, 101.0] * 20)
    assert roll_spread(bouncing, window=20).dropna().gt(0).all()


def test_theil_sen_recovers_slope():
    y = pd.Series(np.arange(40, dtype=float) * 0.01)
    slope = theil_sen_slope(y, window=10)
    assert slope.iloc[-1] == pytest.approx(0.01, rel=1e-6)


def test_features_have_no_lookahead(config):
    klines = _klines(2400)
    bars = build_bars(klines, config)
    base = build_feature_frame(bars, config, klines)
    mutated = bars.copy()
    mutated.loc[mutated.index[-5] :, ["open", "high", "low", "close"]] *= 1.01
    changed = build_feature_frame(mutated, config, klines)
    cutoff = len(base) - 8
    cols = ["parkinson", "theilsen_slope", "zscore", "recent_return"]
    pd.testing.assert_series_equal(base.loc[:cutoff, "parkinson"], changed.loc[:cutoff, "parkinson"])
    for col in cols:
        left = base.loc[:cutoff, col].to_numpy()
        right = changed.loc[:cutoff, col].to_numpy()
        np.testing.assert_allclose(left, right, equal_nan=True)


def test_book_gap_desynchronizes():
    book = LocalOrderBook()
    book.load_snapshot({"lastUpdateId": 10, "bids": [["100", "1"]], "asks": [["101", "1"]]})
    assert book.apply_diff({"U": 11, "u": 12, "b": [["100", "1.5"]], "a": []}) == "applied"
    assert book.best_bid() == (100.0, 1.5)
    assert book.apply_diff({"U": 20, "u": 21, "b": [], "a": []}) == "gap"
    assert book.synced is False


def test_kelly_is_zero_without_calibration():
    size = fractional_kelly(0.6, 0.01, 0.008, 0.25, 0.1, calibrated=False, sample_size=100, min_samples=40)
    assert size == 0.0


def test_model_b_refuses_short_book_history(config, tmp_path):
    with pytest.raises(ValueError):
        make_model_b(10, int(config["model_b"]["min_samples"]))
    isolated = dict(config)
    isolated["_root"] = str(tmp_path)
    isolated["data"] = dict(config["data"])
    isolated["data"]["root"] = "data"
    result = train_model_b(isolated, None)
    assert result["trained"] is False
    assert result["samples"] == 0


def test_adversarial_attacks_are_blocked(config):
    bars = build_bars(_klines(1800), config)
    reports = run_bar_attacks(bars, config, None)
    reports.extend(run_book_attacks(config))
    failed = [item["attack"] for item in reports if not item["quality_blocked"]]
    assert failed == []

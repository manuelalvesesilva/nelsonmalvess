from __future__ import annotations

import numpy as np


def expected_value(p_win: float, avg_win: float, avg_loss: float, cost: float) -> float | None:
    if not np.isfinite([p_win, avg_win, avg_loss, cost]).all():
        return None
    if avg_win < 0 or avg_loss < 0:
        return None
    return float(p_win * avg_win - (1.0 - p_win) * avg_loss - cost)


def fractional_kelly(
    p_win: float,
    avg_win: float,
    avg_loss: float,
    fraction: float,
    max_position_frac: float,
    calibrated: bool,
    sample_size: int,
    min_samples: int,
) -> float:
    if not calibrated or sample_size < min_samples:
        return 0.0
    if avg_loss <= 0 or avg_win <= 0 or not (0.0 < p_win < 1.0):
        return 0.0
    payoff = avg_win / avg_loss
    raw = p_win - (1.0 - p_win) / payoff
    sized = max(0.0, raw) * fraction
    return float(min(sized, max_position_frac))


def expected_shortfall(returns: np.ndarray, alpha: float) -> float | None:
    clean = returns[np.isfinite(returns)]
    if len(clean) < 20:
        return None
    cutoff = np.quantile(clean, alpha)
    tail = clean[clean <= cutoff]
    if len(tail) == 0:
        return None
    return float(-tail.mean())


class AdaptiveThreshold:
    def __init__(self, config: dict):
        self.config = config["threshold"]
        self.value = float(self.config["floor_ev"])

    def update(
        self,
        parkinson: float | None,
        quality_ok: bool,
        hit_rate: float | None,
        extreme_vol: bool,
        deterioration: bool,
    ) -> float:
        floor = float(self.config["floor_ev"])
        raw = floor
        if parkinson is not None and np.isfinite(parkinson):
            ref = float(self.config["vol_ref"])
            raw *= 1.0 + float(self.config["vol_weight"]) * max(0.0, parkinson / ref - 1.0)
        if not quality_ok:
            raw *= 1.0 + float(self.config["quality_weight"])
        if hit_rate is not None and hit_rate < 0.5:
            raw *= 1.0 + float(self.config["hit_weight"]) * (0.5 - hit_rate) / 0.5
        if extreme_vol:
            raw *= 1.0 + float(self.config["extreme_vol_weight"])
        if deterioration:
            raw *= 1.25
        raw = max(raw, floor)
        if raw >= self.value:
            self.value = raw
        else:
            decay = float(self.config["decay"])
            self.value = self.value + decay * (raw - self.value)
        self.value = max(self.value, floor)
        return self.value

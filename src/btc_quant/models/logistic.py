from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_A_FEATURES = [
    "parkinson",
    "roll_spread",
    "theilsen_slope",
    "zscore",
    "recent_return",
    "aggression_imbalance",
]

MODEL_B_FEATURES = MODEL_A_FEATURES + ["queue_imbalance_5", "queue_imbalance_10"]


@dataclass
class ProbabilityModel:
    name: str
    features: list[str]
    pipeline: Pipeline | None = None
    calibrator: CalibratedClassifierCV | None = None
    calibrated: bool = False
    train_samples: int = 0

    def fit(self, frame: pd.DataFrame, validation_fraction: float, min_calibration_samples: int) -> None:
        usable = frame.dropna(subset=self.features + ["target_up"])
        if len(usable) < max(50, min_calibration_samples):
            raise ValueError(f"Amostra insuficiente para {self.name}: {len(usable)}")
        split = int(len(usable) * (1.0 - validation_fraction))
        split = min(max(split, 30), len(usable) - 20)
        train = usable.iloc[:split]
        valid = usable.iloc[split:]
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, solver="lbfgs")),
            ]
        )
        model.fit(train[self.features], train["target_up"].astype(int))
        self.pipeline = model
        self.train_samples = int(len(train))
        if len(valid) >= min_calibration_samples and valid["target_up"].nunique() == 2:
            calibrator = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
            calibrator.fit(valid[self.features], valid["target_up"].astype(int))
            self.calibrator = calibrator
            self.calibrated = True
        else:
            self.calibrator = None
            self.calibrated = False

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"{self.name} ainda não foi treinado")
        matrix = frame[self.features]
        if self.calibrator is not None:
            return self.calibrator.predict_proba(matrix)[:, 1]
        return self.pipeline.predict_proba(matrix)[:, 1]


def make_model_a() -> ProbabilityModel:
    return ProbabilityModel(name="model_a", features=list(MODEL_A_FEATURES))


def make_model_b(sample_count: int, min_samples: int) -> ProbabilityModel:
    if sample_count < min_samples:
        raise ValueError(
            f"Modelo B requer pelo menos {min_samples} snapshots de livro; há {sample_count}."
        )
    return ProbabilityModel(name="model_b", features=list(MODEL_B_FEATURES))

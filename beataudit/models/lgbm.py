"""Model B: LightGBM on beat shape and timing."""

import lightgbm as lgb
import numpy as np

from beataudit.config import load
from beataudit.data.labels import CLASSES
from beataudit.models.features import Beats, table, training_weights


def fit(features: np.ndarray, label: np.ndarray, patient: np.ndarray, seed: int) -> lgb.Booster:
    settings = load("model")["lightgbm"]
    model = lgb.train(
        {
            "objective": "multiclass",
            "num_class": len(CLASSES),
            "num_leaves": settings["leaves"],
            "learning_rate": settings["learning_rate"],
            "min_child_samples": settings["min_child_samples"],
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
            "num_threads": 6,
        },
        lgb.Dataset(features, label, weight=training_weights(label, patient)),
        num_boost_round=settings["trees"],
    )
    return model


def predict(model: lgb.Booster, beats: Beats) -> np.ndarray:
    """Class probabilities, one row per beat."""
    out: np.ndarray = np.asarray(model.predict(table(beats), num_threads=6), dtype=np.float32)
    return out

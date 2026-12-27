"""How good is each model's own burden on the development recordings, with nobody checking? (M0)"""

import numpy as np

from beataudit.config import load
from beataudit.data.labels import V
from beataudit.data.splits import records_for
from beataudit.evals.patients import PREDICTIONS, development_patients


def run_model_alone(model: str) -> dict[str, float]:
    """Pooled V recall and precision, and the burden error per patient."""
    hits = called = real = 0
    for database, record in records_for("development"):
        with np.load(PREDICTIONS / model / database / f"{record}.npz") as stored:
            truth, call = stored["label"] == V, stored["called_v"]
        hits += int((truth & call).sum())
        called += int(call.sum())
        real += int(truth.sum())
    patients = development_patients(model)
    burden = np.array([p.burden for p in patients])
    alone = np.array([p.f.mean() for p in patients])
    with_fusion = np.array([p.burden for p in development_patients(model, fusion_counts=True)])
    error = np.abs(alone - burden)
    worst = int(error.argmax())
    return {
        "patients": len(patients),
        "v_recall_pooled": hits / real,
        "v_precision_pooled": hits / called,
        "median_error": float(np.median(error)),
        "mean_error": float(error.mean()),
        "worst_error": float(error.max()),
        "worst_true": float(burden[worst]),
        "worst_model": float(alone[worst]),
        **{
            f"wrong_side_of_{level:.0%}": int(((burden > level) != (alone > level)).sum())
            for level in load("audit")["thresholds"]
        },
        "largest_change_if_fusion_counts": float(np.abs(with_fusion - burden).max()),
    }

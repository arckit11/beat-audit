"""Write the demo page's data: four LTAFDB patients, and cases to check the page's own M7 against.

Everything comes from saved predictions and the prepared signals. Patients get letters, and the
strips are drawn at random here once, so that every visitor sees the same order.
"""

import base64
import json
from dataclasses import asdict
from typing import Any

import numpy as np

from beataudit.audit.combined import FINAL, combined_interval, fit_prior
from beataudit.audit.normal import stratified_interval
from beataudit.audit.strips import cut_strips
from beataudit.config import ROOT, load
from beataudit.data.labels import V
from beataudit.data.windows import load_prepared
from beataudit.evals.coverage import Patient, draw_strips, reference_of, split_budget
from beataudit.evals.patients import PREDICTIONS, development_patients, load_patient

MODEL = "lightgbm"
SHOWN = 400  # strips per patient, half of them flagged by the model
MARGIN = 0.4  # seconds of signal before the first and after the last beat of a strip
KINDS = {
    "almost none": "Almost no PVCs",
    "near ten": "Close to the 10% line",
    "over": "The model overestimates",
    "under": "The model underestimates",
}


def choose(patients: list[Patient]) -> dict[str, str]:
    """Pick by fixed rules, so that nobody has chosen the prettiest cases."""
    pool = [p for p in patients if p.name.startswith("ltafdb") and (p.f > 0).sum() >= SHOWN // 2]
    rules = {
        "near ten": lambda p: abs(p.burden - 0.10),
        "over": lambda p: p.burden - p.f.mean(),
        "under": lambda p: p.f.mean() - p.burden,
        "almost none": lambda p: p.burden,
    }
    chosen: dict[str, str] = {}
    for kind, rule in rules.items():
        chosen[kind] = min((p for p in pool if p.name not in chosen.values()), key=rule).name
    return chosen


def encode(values: np.ndarray) -> str:
    return base64.b64encode(values.astype(np.int8).tobytes()).decode()


def export_patient(name: str, letter: str, kind: str, rng: np.random.Generator) -> dict[str, Any]:
    database, record = name.split("-")
    item = load_prepared(database, record)
    path = PREDICTIONS / MODEL / database / f"{record}.npz"
    patient = load_patient(path)
    rate = int(load("data")["rate_hz"])
    with np.load(path) as stored:
        position, label, called = stored["position"], stored["label"], stored["called_v"]
        strips = cut_strips(position / rate, stored["segment"])
    quiet, flagged = np.flatnonzero(patient.f == 0), np.flatnonzero(patient.f > 0)
    half = SHOWN // 2
    order = np.empty(SHOWN, dtype=int)  # alternate, so that every prefix is split evenly
    order[0::2] = quiet[draw_strips(len(quiet), half, 1, rng)[0]]
    order[1::2] = flagged[draw_strips(len(flagged), half, 1, rng)[0]]
    shown = []
    for index in order:
        beats = position[strips[index]]
        start, end = beats[0] - round(MARGIN * rate), beats[-1] + round(MARGIN * rate)
        cut = np.pad(item.signal, round(rate))[start + rate : end + rate].astype(float)
        scale = max(np.abs(cut).max(), 1e-6) / 127
        shown.append(
            {
                "signal": encode(np.rint(cut / scale)),
                "beats": (beats - start).tolist(),
                "pvc": (label[strips[index]] == V).astype(int).tolist(),
                "called": called[strips[index]].astype(int).tolist(),
            }
        )
    return {
        "letter": letter,
        "kind": KINDS[kind],
        "unflagged": len(quiet),
        "flagged": len(flagged),
        "modelBurden": float(patient.f.mean()),
        "trueBurden": patient.burden,
        "strips": shown,
    }


def reference_cases(patients: list[Patient], rng: np.random.Generator) -> list[dict[str, Any]]:
    """Inputs and Python answers. 2,000,000 draws make the random error of the answers tiny."""
    cases = []
    for number, budget in enumerate([10, 25, 50, 100, 200, 400] * 4):
        patient = patients[(number * 7) % len(patients)]
        others = [reference_of(p) for p in patients if p.name != patient.name]
        prior = fit_prior(others)
        y, f = patient.y, patient.f
        quiet, flagged = np.flatnonzero(f == 0), np.flatnonzero(f > 0)
        sizes = (len(quiet), len(flagged))
        checks = split_budget(budget, *sizes)
        in_quiet = quiet[draw_strips(sizes[0], checks[0], 1, rng)]
        at = flagged[draw_strips(sizes[1], checks[1], 1, rng)]
        burden = float(f.mean())
        low, high = combined_interval(
            y[in_quiet], y[at], f[at], sizes, burden, prior, rng, FINAL, posterior_draws=2_000_000
        )
        usual = stratified_interval([y[in_quiet], y[at] - f[at]], list(sizes), burden)
        cases.append(
            {
                "prior": asdict(prior),
                "sizes": sizes,
                "modelBurden": burden,
                "yUnflagged": y[in_quiet][0].tolist(),
                "yFlagged": y[at][0].tolist(),
                "fFlagged": f[at][0].tolist(),
                "m7": [float(low[0]), float(high[0])],
                "usual": [float(usual[0][0]), float(usual[1][0])],
            }
        )
    return cases


def main() -> None:
    rng = np.random.default_rng(int(load("audit")["seed"]))
    patients = development_patients(MODEL)
    chosen = choose(patients)
    # The prior must not contain the four patients that the page shows.
    prior = fit_prior([reference_of(p) for p in patients if p.name not in chosen.values()])
    shown = [
        export_patient(chosen[kind], letter, kind, rng) for kind, letter in zip(KINDS, "ABCD", strict=True)
    ]
    out = ROOT / "web" / "public" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rate": 128, "prior": asdict(prior), "patients": shown}))
    cases = ROOT / "web" / "tests" / "cases.json"
    cases.parent.mkdir(parents=True, exist_ok=True)
    cases.write_text(json.dumps(reference_cases(patients, rng)))
    print({kind: name for kind, name in chosen.items()}, f"{out.stat().st_size / 1e6:.2f} MB")
    for one in shown:
        print(one["letter"], one["kind"], f"true {one['trueBurden']:.2%}, model {one['modelBurden']:.2%}")


if __name__ == "__main__":
    main()

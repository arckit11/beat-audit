"""Run a trained classifier over recordings and keep only per-beat predictions."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from beataudit.config import ROOT, load
from beataudit.data.labels import DROPPED, V
from beataudit.data.splits import records_for
from beataudit.data.windows import Prepared, load_prepared
from beataudit.models import cnn, lgbm
from beataudit.models.features import gather
from beataudit.models.train import MODELS

PREDICTIONS = ROOT / "artifacts" / "predictions"


def load_threshold(model: str) -> float:
    return float(json.loads((MODELS / f"{model}.json").read_text())["threshold"])


def save_prediction(path: Path, items: list[Prepared], probability: np.ndarray, threshold: float) -> None:
    """Store class, V probability and V call of every usable beat, but no signal.

    items: the segments of one recording in time order. Most recordings have only one.
    """
    usable = [item.label != DROPPED for item in items]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez(
        part,
        patient=items[0].patient,
        position=np.concatenate([item.position[keep] for item, keep in zip(items, usable, strict=True)]),
        label=np.concatenate([item.label[keep] for item, keep in zip(items, usable, strict=True)]),
        segment=np.repeat(np.arange(len(items)), [int(keep.sum()) for keep in usable]),
        probability_v=probability[:, V].astype(np.float16),
        called_v=probability[:, V] >= threshold,
        dropped=sum(int((~keep).sum()) for keep in usable),
    )
    part.replace(path)


class Predictor:
    """A trained classifier with its threshold, ready for new recordings."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.threshold = load_threshold(name)
        self.trees: lgb.Booster | None = None
        self.networks: list[torch.nn.Module] = []
        if name == "lightgbm":
            self.trees = lgb.Booster(model_file=MODELS / "lightgbm.txt")
            return
        for seed in load("model")["cnn"]["seeds"]:
            network = cnn.BeatNet().cuda().to(memory_format=torch.channels_last)
            network.load_state_dict(torch.load(MODELS / f"cnn_seed{seed}.pt"))
            self.networks.append(network)

    def __call__(self, recordings: list[Prepared]) -> np.ndarray:
        """Class probabilities of the usable beats. The CNN averages its three seeds."""
        beats = gather(recordings)
        if self.trees is not None:
            return lgbm.predict(self.trees, beats)
        data = cnn.OnGpu.load(beats)
        index = torch.arange(len(beats), device="cuda")
        parts = [cnn.predict(network, data, index) for network in self.networks]
        out: np.ndarray = torch.stack(parts).mean(dim=0).cpu().numpy()
        return out


def model_files(name: str) -> list[Path]:
    """Files that define a trained model, for the hash in the preregistration."""
    files = MODELS.glob("lightgbm.txt" if name == "lightgbm" else "cnn_seed*.pt")
    return [MODELS / f"{name}.json", *sorted(files)]


def predict_development(name: str) -> None:
    predictor = Predictor(name)
    for database, record in records_for("development"):
        path = PREDICTIONS / name / database / f"{record}.npz"
        item = load_prepared(database, record)
        save_prediction(path, [item], predictor([item]), predictor.threshold)

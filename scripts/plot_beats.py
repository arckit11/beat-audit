"""Plot ten random beats of each class, to check by eye that labels sit on the right beats."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from beataudit.config import ROOT
from beataudit.data.labels import CLASSES
from beataudit.models.features import RATE
from beataudit.models.train import training_beats


def main() -> None:
    beats, _ = training_beats()
    rng = np.random.default_rng(20261227)
    figure, axes = plt.subplots(len(CLASSES), 10, figsize=(20, 7), sharex=True)
    offsets = np.arange(-RATE, RATE)
    for row, name in enumerate(CLASSES):
        for axis, beat in zip(axes[row], rng.choice(np.flatnonzero(beats.label == row), 10), strict=True):
            axis.plot(offsets / RATE, beats.signal[beats.position[beat] + offsets], color="black", lw=0.8)
            axis.axvline(0, color="tab:red", lw=0.5)
            axis.set_title(f"{name}  {beats.patient[beat]}", fontsize=7)
            axis.tick_params(labelsize=6)
    figure.supxlabel("seconds from the marked beat")
    figure.tight_layout()
    path = ROOT / "reports" / "data" / "ten_beats_per_class.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=80)
    print(path)


if __name__ == "__main__":
    main()

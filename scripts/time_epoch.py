"""Time one CNN training epoch on random data of the real size.

The network is a stand-in with the shape the plan describes: two small residual
branches over a 0.7 s beat window and a 6 s context window at 128 Hz, joined with
8 RR ratios. The labels are random, so only speed and memory mean anything here.
Writes reports/preflight/epoch_timing.json.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
# Annotated beats in MIT-BIH, SVDB and INCART, before any are dropped: an upper bound.
BEATS = 109_494 + 184_583 + 175_907
RATE_HZ = 128
BEAT_SAMPLES = round(0.7 * RATE_HZ)
CONTEXT_SAMPLES = 6 * RATE_HZ
RR_RATIOS = 8
CLASSES = 4
BATCH = 1024
# Assumed training schedule, used only for the projection.
SEEDS, FOLDS, EPOCHS = 3, 5, 30


class ResidualBlock(nn.Module):
    """Two convolutions with a shortcut; halves the length."""

    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels_out),
            nn.ReLU(),
            nn.Conv1d(channels_out, channels_out, 7, padding=3, bias=False),
            nn.BatchNorm1d(channels_out),
        )
        self.shortcut = nn.Conv1d(channels_in, channels_out, 1, stride=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.shortcut(x))


class StandInCnn(nn.Module):
    """Stand-in for the Phase 4 model."""

    def __init__(self) -> None:
        super().__init__()
        self.beat = self._branch()
        self.context = self._branch()
        self.head = nn.Sequential(
            nn.Linear(2 * 128 + RR_RATIOS, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, CLASSES)
        )

    @staticmethod
    def _branch() -> nn.Sequential:
        return nn.Sequential(
            ResidualBlock(1, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, beat: torch.Tensor, context: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([self.beat(beat), self.context(context), rr], dim=1)
        logits: torch.Tensor = self.head(joined)
        return logits


def random_windows(folder: Path, rng: np.random.Generator) -> np.memmap:
    """Write random float16 windows to disk in blocks, so RAM use stays small."""
    shape = (BEATS, BEAT_SAMPLES + CONTEXT_SAMPLES)
    windows = np.memmap(folder / "windows.f16", dtype=np.float16, mode="w+", shape=shape)
    for start in range(0, BEATS, 20_000):
        block = windows[start : start + 20_000]
        block[:] = rng.standard_normal(block.shape, dtype=np.float32)
    windows.flush()
    return windows


def time_epoch(windows: np.memmap, rng: np.random.Generator) -> dict[str, float]:
    """Train for one full epoch from the memory-mapped file and measure it."""
    device = torch.device("cuda")
    model = StandInCnn().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    loss_function = nn.CrossEntropyLoss(weight=torch.ones(CLASSES, device=device))
    ratios = rng.standard_normal((BEATS, RR_RATIOS), dtype=np.float32)
    labels = rng.integers(0, CLASSES, BEATS)
    order = rng.permutation(BEATS)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for start in range(0, BEATS, BATCH):
        rows = np.sort(order[start : start + BATCH])
        signal = torch.from_numpy(np.asarray(windows[rows])).to(device).float().unsqueeze(1)
        rr = torch.from_numpy(ratios[rows]).to(device)
        target = torch.from_numpy(labels[rows]).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(signal[..., :BEAT_SAMPLES], signal[..., BEAT_SAMPLES:], rr)
            loss = loss_function(logits, target)
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
    torch.cuda.synchronize()
    return {
        "epoch_seconds": time.perf_counter() - started,
        "peak_vram_gb": torch.cuda.max_memory_reserved() / 1e9,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main() -> None:
    rng = np.random.default_rng(20261227)
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=artifacts) as folder:
        measured = time_epoch(random_windows(Path(folder), rng), rng)
    # Each fold trains on 1 - 1/FOLDS of the data; the final model trains on all of it.
    epochs = SEEDS * EPOCHS * (FOLDS * (1 - 1 / FOLDS) + 1)
    result = {
        "device": torch.cuda.get_device_name(),
        "beats": BEATS,
        "batch_size": BATCH,
        **measured,
        "assumed_schedule": {"seeds": SEEDS, "folds": FOLDS, "epochs": EPOCHS},
        "projected_training_hours": measured["epoch_seconds"] * epochs / 3600,
    }
    target = ROOT / "reports" / "preflight" / "epoch_timing.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(target.read_text())


if __name__ == "__main__":
    main()

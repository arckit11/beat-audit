"""Model C: a small 1D convolutional network on beat shape, nearby rhythm and beat timing."""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from beataudit.config import load
from beataudit.data.labels import CLASSES
from beataudit.models.features import (
    BEAT_OFFSETS,
    CONTEXT,
    CONTEXT_OFFSETS,
    RATE,
    RR_NAMES,
    Beats,
    nearby_shapes,
    training_weights,
)

BEAT_START = CONTEXT // 2 + int(BEAT_OFFSETS[0])
BEAT_END = BEAT_START + len(BEAT_OFFSETS)
CONTEXT_STEP = 2  # rhythm does not need the full 128 Hz


def convolution(channels_in: int, channels_out: int, size: int, stride: int = 1) -> nn.Conv2d:
    """A 1D convolution along time, written as 2D with height 1.

    The result is the same. In channels-last order the 2D form trains about four times faster on
    the RTX 4050 (13 against 52 ms per batch).
    """
    return nn.Conv2d(
        channels_in, channels_out, (1, size), stride=(1, stride), padding=(0, size // 2), bias=False
    )


class ResidualBlock(nn.Module):
    """Two convolutions with a shortcut around them. Halves the length."""

    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            convolution(channels_in, channels_out, 7, stride=2),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
            convolution(channels_out, channels_out, 7),
            nn.BatchNorm2d(channels_out),
        )
        self.shortcut = convolution(channels_in, channels_out, 1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.shortcut(x))


def branch(channels: int) -> nn.Sequential:
    return nn.Sequential(
        ResidualBlock(channels, 32),
        ResidualBlock(32, 64),
        ResidualBlock(64, 128),
        nn.AdaptiveAvgPool2d((1, 4)),  # keeps a rough idea of where in the window something was
        nn.Flatten(),
        nn.Linear(512, 128),
        nn.ReLU(),
    )


class BeatNet(nn.Module):
    """A 0.7 s window for shape, a 6 s window for rhythm, and eight RR ratios for timing.

    The shape branch also sees how the beat differs from the average of nearby beats. What is
    abnormal for one patient can be normal for another.
    """

    def __init__(self) -> None:
        super().__init__()
        self.beat, self.context = branch(2), branch(1)
        self.head = nn.Sequential(
            nn.Linear(256 + len(RR_NAMES), 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES))
        )

    def forward(self, window: torch.Tensor, nearby: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        """window: the 6 s around each beat at 128 Hz. The beat window is cut from its middle.

        nearby: average beat window of up to ten beats on each side.
        """
        order = torch.channels_last
        beat = window[:, BEAT_START:BEAT_END]
        shape = self.beat(torch.stack([beat, beat - nearby], 1)[:, :, None].contiguous(memory_format=order))
        window = window[:, None, None]
        rhythm = self.context(window[..., ::CONTEXT_STEP].contiguous(memory_format=order))
        logits: torch.Tensor = self.head(torch.cat([shape, rhythm, rr], dim=1))
        return logits


@dataclass(frozen=True)
class OnGpu:
    """The beats' signal and timing on the GPU, so that cutting windows costs almost nothing."""

    signal: torch.Tensor
    position: torch.Tensor
    nearby: torch.Tensor
    rr: torch.Tensor
    label: torch.Tensor
    offsets: torch.Tensor

    @staticmethod
    def load(beats: Beats) -> "OnGpu":
        return OnGpu(
            torch.from_numpy(beats.signal).cuda(),
            torch.from_numpy(beats.position).cuda(),
            torch.from_numpy(nearby_shapes(beats)).cuda(),
            torch.from_numpy(beats.rr).cuda(),
            torch.from_numpy(beats.label.astype(np.int64)).cuda(),
            torch.from_numpy(CONTEXT_OFFSETS.copy()).cuda(),
        )

    def windows(self, index: torch.Tensor) -> torch.Tensor:
        cut: torch.Tensor = self.signal[self.position[index][:, None] + self.offsets].float()
        return cut


def augment(window: torch.Tensor, nearby: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random height, direction, slow baseline wave and noise, as another device might add."""
    amount = load("model")["cnn"]["augment"]
    count, length = window.shape

    def draw(low: float, high: float) -> torch.Tensor:
        return torch.empty(count, 1, device=window.device).uniform_(low, high)

    time = torch.arange(length, device=window.device) / RATE
    wave = torch.sin(2 * torch.pi * (draw(0.1, 0.6) * time + draw(0, 1)))
    turned = torch.where(draw(0, 1) < amount["flip"], -1.0, 1.0)
    factor = turned * draw(1 - amount["scale"], 1 + amount["scale"])
    noise = torch.randn_like(window) * amount["noise"] * draw(0, 1)
    return window * factor + wave * amount["wander"] * draw(0, 1) + noise, nearby * factor


@torch.inference_mode()
def predict(model: nn.Module, data: OnGpu, index: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    """Class probabilities on the GPU, one row per beat."""
    model.eval()
    parts = []
    for part in torch.split(index, batch):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(data.windows(part), data.nearby[part].float(), data.rr[part])
        parts.append(logits.float().softmax(dim=1))
    return torch.cat(parts) if parts else torch.empty((0, len(CLASSES)), device="cuda")


class RunningAverage:
    """A slowly moving average of the weights, which gives steadier models than the last step."""

    def __init__(self, model: nn.Module, keep: float) -> None:
        self.model = copy.deepcopy(model)
        self.keep, self.steps = keep, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        keep = min(self.keep, (1 + self.steps) / (10 + self.steps))  # move faster at the start
        for mine, new in zip(self.model.state_dict().values(), model.state_dict().values(), strict=True):
            if mine.is_floating_point():
                mine.lerp_(new, 1 - keep)
            else:
                mine.copy_(new)


def hold_out_patients(patient: np.ndarray, share: float, seed: int) -> np.ndarray:
    """True for beats of a random share of the patients, used to decide when to stop."""
    names = np.unique(patient)
    count = max(4, round(share * len(names)))
    chosen = np.random.default_rng(seed).choice(names, count, replace=False)
    return np.isin(patient, chosen)


def fit(beats: Beats, data: OnGpu, index: np.ndarray, seed: int) -> tuple[nn.Module, list[float]]:
    """Train on the given beats. Returns the best model and the validation loss per epoch.

    Beats are drawn with the balancing weights as chances, so the loss needs no weights. The
    patients that decide when to stop are part of `index`; test patients are never looked at.
    """
    settings = load("model")["cnn"]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True  # let the driver pick its fastest convolution
    held_out = hold_out_patients(beats.patient[index], settings["validation_share"], seed)
    train, valid = index[~held_out], index[held_out]
    chance = torch.from_numpy(training_weights(beats.label[train], beats.patient[train])).double()
    valid_weight = torch.from_numpy(training_weights(beats.label[valid], beats.patient[valid])).cuda()
    train_gpu, valid_gpu = torch.from_numpy(train).cuda(), torch.from_numpy(valid).cuda()

    model = BeatNet().cuda().to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    batch, epochs = settings["batch_size"], settings["max_epochs"]
    steps = settings["beats_per_epoch"] // batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * steps)
    scaler = torch.amp.GradScaler("cuda")
    average = RunningAverage(model, settings["averaging"])
    history: list[float] = []
    best = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        drawn = torch.multinomial(chance, steps * batch, replacement=True).cuda()
        for part in torch.split(train_gpu[drawn], batch):
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(*augment(data.windows(part), data.nearby[part].float()), data.rr[part])
                loss = nn.functional.cross_entropy(logits, data.label[part])
            optimiser.zero_grad(set_to_none=True)
            torch.autograd.backward(scaler.scale(loss))
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            average.update(model)
        right = predict(average.model, data, valid_gpu).gather(1, data.label[valid_gpu][:, None])[:, 0]
        score = float((-right.clamp_min(1e-7).log() * valid_weight).mean())
        if not history or score < min(history):
            best = copy.deepcopy(average.model.state_dict())
        history.append(score)
        if len(history) - int(np.argmin(history)) > settings["patience"]:
            break
    model.load_state_dict(best)
    return model, history

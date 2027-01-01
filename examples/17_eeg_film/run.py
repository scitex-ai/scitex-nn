"""Train on the film's EEG, evaluate on held-out people, and draw its result."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio
from recordings import SAMPLE_RATE, SECONDS, load_recordings
from render import CHANNELS, render_score, render_waves, resolve_font
from torch import nn

import scitex_nn

START_HZ = 40.0
TRAIN_CHANNELS = ("O1", "Oz", "O2")
TRAIN_PEOPLE = 80


def make_filter():
    return scitex_nn.DifferentiableBandPassFilter(
        SAMPLE_RATE,
        SAMPLE_RATE,
        pha_low_hz=START_HZ,
        pha_high_hz=START_HZ + 1,
        pha_n_bands=1,
        amp_low_hz=60.0,
        amp_high_hz=70.0,
        amp_n_bands=1,
    )


class EyeStateClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = make_filter()
        self.norm = nn.BatchNorm1d(len(TRAIN_CHANNELS))
        self.classify = nn.Linear(len(TRAIN_CHANNELS), 1)
        nn.init.constant_(self.classify.weight, 1 / len(TRAIN_CHANNELS))

    def forward(self, windows):
        filtered = self.filter(windows)[:, :, 0]
        log_power = (filtered.square().mean(dim=-1) + 1e-3).log()
        return self.classify(self.norm(log_power)).squeeze(-1)


def rereference(recording):
    # Remove the average across the 64 electrodes at each sample.
    signal = torch.from_numpy(recording).float()
    return signal - signal.mean(dim=1, keepdim=True)


def prepare_training(recordings, electrodes):
    indices = [electrodes.index(name) for name in TRAIN_CHANNELS]
    windows = []
    for recording in recordings:
        signal = rereference(recording)
        signal = signal.reshape(2, len(electrodes), SECONDS, SAMPLE_RATE)
        windows.append(signal.transpose(1, 2)[:, :, indices])
    all_windows = torch.stack(windows)
    return all_windows - all_windows.mean(dim=-1, keepdim=True)


def labeled_windows(windows, people):
    inputs = windows[people].reshape(-1, len(TRAIN_CHANNELS), SAMPLE_RATE)
    # Each person contributes one recording per class. All windows from that
    # person stay in the same split.
    labels = torch.tensor([0.0, 1.0]).repeat(len(people)).repeat_interleave(SECONDS)
    return inputs, labels


def train_and_evaluate(windows):
    permutation = np.random.default_rng(1).permutation(len(windows))
    train, test = permutation[:TRAIN_PEOPLE], permutation[TRAIN_PEOPLE:]
    training, train_labels = labeled_windows(windows, train)
    evaluation, test_labels = labeled_windows(windows, test)

    torch.manual_seed(0)
    model = EyeStateClassifier()
    optimizer = torch.optim.Adam(
        [
            {"params": [model.filter.pha_mids], "lr": 0.2},
            {
                "params": [*model.norm.parameters(), *model.classify.parameters()],
                "lr": 0.01,
                "weight_decay": 1e-3,
            },
        ]
    )
    centers = [model.filter.pha_mids.item()]
    for _ in range(300):
        batch = torch.randint(len(training), (256,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(training[batch]), train_labels[batch]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.filter.pha_mids.clamp_(2, 45)
            centers.append(model.filter.pha_mids.item())

    model.eval()
    with torch.no_grad():
        correct = int(((model(evaluation) > 0) == test_labels.bool()).sum().item())
    return np.asarray(centers), train, test, correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("eeg-film"))
    parser.add_argument("--data-cache", type=Path, help="Resting EEG archive to reuse")
    parser.add_argument("--font", type=Path, help="Noto Sans CJK JP Bold font file")
    args = parser.parse_args()

    font = resolve_font(args.font)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    data_cache = args.data_cache or args.output / "resting-eeg.npz"
    recordings, electrodes = load_recordings(data_cache)

    # The animation shows participant S011, with the film's eight electrodes
    # and the same reference, after removing each trace's temporal mean.
    signal = rereference(recordings[10])
    signal -= signal.mean(dim=-1, keepdim=True)
    signal = signal[:, [electrodes.index(name) for name in CHANNELS]]
    windows = prepare_training(recordings, electrodes)
    del recordings

    centers, train, test, correct = train_and_evaluate(windows)
    del windows
    total = len(test) * 2 * SECONDS
    print(f"Participants: {len(train)} training, {len(test)} held out", flush=True)
    print(f"Center: {centers[0]:.3f} Hz → {centers[-1]:.3f} Hz", flush=True)
    print(
        f"Correct: {correct:,}/{total:,} ({correct / total:.1%}); guessing: 50%",
        flush=True,
    )

    report = {
        "center_hz": centers.tolist(),
        "training_ids": [f"S{person + 1:03d}" for person in train.tolist()],
        "held_out_ids": [f"S{person + 1:03d}" for person in test.tolist()],
        "correct_windows": correct,
        "total_windows": total,
        "chance_accuracy": 0.5,
        "scitex_nn": scitex_nn.__version__,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
    }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    render_score(args.output / "evaluation.html", len(test), correct, total)
    render_waves(args.output / "waves.mp4", signal, centers, make_filter(), font)


if __name__ == "__main__":
    main()

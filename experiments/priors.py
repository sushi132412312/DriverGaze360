"""Vehicle-state priors fitted from training gaze only (slide 13)."""

import csv
from pathlib import Path

import cv2
import numpy as np

from .protocol import SIZE, SPEED_BINS, STEER_BINS, save_csv, splits

H, W = SIZE
T = 16
SHRINKAGE = 100
SIGMA = 10
EPS = 1e-8
GLOBAL = 15


def check(test, message):
    if not test:
        raise ValueError(message)


def load_recording(info):
    path, expected_frames, expected_clips = info
    with path.open(encoding="utf-8-sig") as stream:
        fields = next(csv.reader(stream))
    names = ["Frame", "steer", "vel_x", "vel_y", "gaze_x", "gaze_y"]
    table = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=[fields.index(f) for f in names])
    check(np.isfinite(table).all(), f"Missing data in {path}")
    check(
        np.array_equal(table[:, 0], np.arange(1, len(table) + 1)), f"Frame numbers not consecutive in {path}"
    )
    starts = range(30, len(table) - T, 8)  # DG360Dataset.make_samples
    if expected_frames is not None:
        check(
            (len(table), len(starts)) == (expected_frames, expected_clips),
            f"Incorrect frame or clip count in {path}",
        )
    return table[:, 1:4], table[:, 4:6], starts


def state_group(state16):
    # The only prediction inputs are these 16 rows, ending at the scored frame.
    check(state16.shape == (T, 3), "State must have 16 frames and 3 channels")
    steer = state16[:, 0].mean()
    speed = np.hypot(state16[:, 1], state16[:, 2]).mean()
    group = int(
        np.searchsorted(STEER_BINS, steer, side="left") + 5 * np.searchsorted(SPEED_BINS, speed, side="left")
    )
    return group, float(speed), float(steer)


def target_pixels(gaze, start):
    # Reproduce DG360Dataset._make_fixation_mask: current 16 and up to 16
    # following observations. This is a training label or scoring target only.
    xy = gaze[start : start + 2 * T] * (W / 6400, H / 720)
    x, y = np.rint(xy).astype(np.int64).T
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return np.unique(x[valid] + W * y[valid])


def fit(csv_root: Path, out: Path):
    """Use train29 only. Never fit on target or supplementary validation annotations."""
    train = {
        r.name: (csv_root / r.relative / "sim_gaze_df.csv", r.frames, r.clips) for r in splits()["train29"]
    }
    out.mkdir(parents=True, exist_ok=True)
    hist = np.zeros((GLOBAL + 1, W * H), dtype=np.float32)
    counts = np.zeros(GLOBAL + 1, dtype=np.int64)
    train_rows = []
    for rec, info in train.items():
        state, gaze, starts = load_recording(info)
        train_rows.append(dict(recording=rec, frames=len(state), clips=len(starts)))
        for start in starts:
            group, _, _ = state_group(state[start : start + T])
            points = target_pixels(gaze, start)
            check(len(points) > 0, f"Missing training label: {rec} {start}")
            for idx in (group, GLOBAL):
                hist[idx, points] += 1.0 / len(points)
                counts[idx] += 1
    check(counts[-1] == counts[:-1].sum() == 6066, "Incorrect training size")
    global_map = hist[GLOBAL] / float(counts[GLOBAL])
    means = (hist + SHRINKAGE * global_map) / (counts[:, None] + SHRINKAGE)
    maps = np.stack([cv2.GaussianBlur(row.reshape(H, W), (0, 0), SIGMA).ravel() for row in means])
    # Match Metrics.sim's in-place preprocessing and Metrics.nss in utils/metrics.py.
    maps -= maps.min(axis=1, keepdims=True)
    maps /= maps.sum(axis=1, keepdims=True) + EPS
    np.savez_compressed(
        out / "priors.npz",
        conditional=maps[:GLOBAL].reshape(GLOBAL, H, W),
        baseline=maps[GLOBAL].reshape(H, W),
        counts=counts[:GLOBAL],
    )
    z = (maps - maps.mean(axis=1, keepdims=True)) / (maps.std(axis=1, ddof=1, keepdims=True) + EPS)
    check(np.isfinite(z).all(), "Invalid prior")
    save_csv(out / "train_recordings.csv", train_rows)
    print("Training group counts, then total:", counts.tolist())
    return z

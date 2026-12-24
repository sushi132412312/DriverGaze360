"""Split definitions, named training recipes and file formats. Standard library only."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "final"
MANIFEST = ROOT / "results" / "subset_manifest.json"
EXTRA = Path(__file__).with_name("extra6.csv")
HUB_REPO = "dfki-av/drivergaze360"
REVISION = "9c25c0e33f259ffb247829b290d289f63bf48c17"
METRICS = ("kld", "cc", "sim", "nss")
SIZE = (224, 1120)
VAL_SPLITS = ("main5", "extra6")
CORE = ("objseg", "pg", "pg_w0")
STEER_BINS = (-0.1, -0.02, 0.02, 0.1)
SPEED_BINS = (2, 8)


@dataclass(frozen=True)
class Recipe:
    folder: str
    label: str
    mask: str
    gated: bool
    pano: bool
    cosine: bool
    w_nss: float


RUNS = {
    "objseg": Recipe("train_objseg", "ObjSeg", "all", False, False, False, 0.0),
    "pg": Recipe("train_b_pg", "PG_w005", "att", True, True, True, 0.05),
    "pg_w0": Recipe("train_b_pg_w0", "PG_w0", "att", True, True, True, 0.0),
    # Optional controls. These are not part of the 3 reported training runs.
    "b_train": Recipe("train_b_train", "B_train", "att", False, False, True, 0.05),
    "b_gated": Recipe("train_b_gated", "B_gated", "att", True, False, True, 0.05),
}


@dataclass(frozen=True)
class Recording:
    name: str
    frames: int
    clips: int
    split: str

    @property
    def partition(self) -> str:
        return "train" if self.split == "train29" else "val"

    @property
    def starts(self) -> range:
        # Zero-based start. End-frame filenames and result keys are one-based.
        return range(30, self.frames - 16, 8)

    @property
    def relative(self) -> Path:
        return Path(self.partition) / self.name

    def __post_init__(self):
        if not re.fullmatch(r"C\d{3}/\d{3}/\d{3}(?:-\d+)?", self.name):
            raise ValueError(f"Invalid recording identifier: {self.name}")
        if self.split not in ("train29", *VAL_SPLITS) or len(self.starts) != self.clips or not self.clips:
            raise ValueError(f"Inconsistent recording: {self}")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def splits() -> dict[str, list[Recording]]:
    expected = (ROOT / "results/batch-2/subset.sha256").read_text().strip()
    if digest(MANIFEST) != expected:
        raise ValueError("Training manifest SHA-256 mismatch. Restore results/subset_manifest.json.")
    doc = json.loads(MANIFEST.read_text(encoding="utf8"))
    if doc["repo"] != HUB_REPO or doc["revision"] != REVISION:
        raise ValueError("Dataset revision differs from the archived experiment")
    out = {}
    for key, part in (("train29", "train"), ("main5", "val")):
        out[key] = [
            Recording(
                Path(r["path"]).relative_to(Path("dataset") / part).as_posix(), r["frames"], r["clips"], key
            )
            for r in doc["splits"][part]["recordings"]
        ]
    with EXTRA.open(encoding="utf-8-sig", newline="") as f:
        out["extra6"] = [
            Recording(r["recording"], int(r["frames"]), int(r["clips"]), "extra6") for r in csv.DictReader(f)
        ]
    if len({r.name for recs in out.values() for r in recs}) != 40:
        raise ValueError("Overlapping or missing recordings")
    for key, n, clips in (("train29", 29, 6066), ("main5", 5, 6138), ("extra6", 6, 2508)):
        if len(out[key]) != n or sum(r.clips for r in out[key]) != clips:
            raise ValueError(f"Incorrect number of recordings or clips in {key}")
    drivers = {k: {r.name.split("/")[0] for r in v} for k, v in out.items()}
    if drivers["extra6"] & drivers["train29"] or len(drivers["extra6"]) != 6:
        raise ValueError("extra6 must contain six drivers outside train29")
    return out


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No records for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

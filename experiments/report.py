"""Recompute clip-weighted scores and compare them to the presentation. No GPU required."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .protocol import METRICS, REFERENCE, RUNS, VAL_SPLITS, save_csv, splits

# A/B checkpoints use zero-based numbers. ObjSeg_epoch5 is one-based.
NEW_FILES = {
    "ObjSeg_ep5": ("objseg", ""),
    "PG_w0_avg3": ("pg_w0", "soup_avg3_"),
    "PG_w005_avg3": ("pg", "soup_avg3_"),
    "PG_w0_avg5": ("pg_w0", "soup_avg5_"),
}
BASELINES = (
    "A_ep4",
    "B_ep4",
    "A_avg5",
    "B_avg5",
    "B_avg3",
    "B_prior_hard12",
    "B_prior_soft12",
    "B_prior_softAll",
)


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def reference(new_only=False):
    rows = read_csv(REFERENCE / "metrics.csv")
    methods = set(NEW_FILES) | set(BASELINES)
    keys = {(r["split"], r["method"]) for r in rows}
    if len(rows) != len(keys) or keys != {(s, m) for s in VAL_SPLITS for m in methods}:
        raise ValueError("Expected 12 distinct methods on both validation splits")
    return [r for r in rows if not new_only or r["method"] in NEW_FILES]


def recording_metrics(results: Path, new_only=False):
    """Map raw files by (recording, end frame) rather than assuming a common row order."""
    out = []
    partitions = splits()
    for split in VAL_SPLITS:
        recs = partitions[split]
        expected = {(r.name, start + 16) for r in recs for start in r.starts}
        files = defaultdict(list)
        for spec in reference(new_only):
            if spec["split"] != split:
                continue
            method = spec["method"]
            if method in NEW_FILES:
                run, prefix = NEW_FILES[method]
                path = results / RUNS[run].folder / f"{prefix}{split}_per_clip.csv"
                files[path].append((method, ""))
            else:
                path = results / "zero_retrain" / f"{split}_per_clip.csv"
                files[path].append((method, method + "_"))
        for path, methods in files.items():
            by_rec = defaultdict(list)
            seen = set()
            for row in read_csv(path):
                key = row["recording"], int(row["frame"])
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected or duplicate clip {key} in {path}")
                seen.add(key)
                by_rec[key[0]].append(row)
            if seen != expected:
                raise ValueError(f"{path} is missing {len(expected - seen)} clips")
            for method, prefix in methods:
                for rec in recs:
                    subset = by_rec[rec.name]
                    values = {m: [float(row[prefix + m]) for row in subset] for m in METRICS}
                    if not all(math.isfinite(v) for col in values.values() for v in col):
                        raise ValueError(f"Non-finite metrics for {method} in {rec.name}")
                    out.append(
                        {
                            "split": split,
                            "method": method,
                            "recording": rec.name,
                            "clips": len(subset),
                            **{m: mean(col) for m, col in values.items()},
                            "kld_gt5": sum(v > 5 for v in values["kld"]),
                        }
                    )
    return out


def aggregate(rows, new_only=False):
    partitions = splits()
    specs = reference(new_only)
    expected = {(s["split"], s["method"], r.name): r.clips for s in specs for r in partitions[s["split"]]}
    grouped = defaultdict(list)
    for row in rows:
        key = row["split"], row["method"], row["recording"]
        if int(row["clips"]) != expected.pop(key, None):
            raise ValueError(f"Unexpected, duplicate or miscounted recording {key}")
        if not 0 <= int(row["kld_gt5"]) <= int(row["clips"]):
            raise ValueError(f"Invalid high-error count {key}")
        if not all(math.isfinite(float(row[m])) for m in METRICS):
            raise ValueError(f"Non-finite metrics {key}")
        grouped[key[:2]].append(row)
    if expected:
        raise ValueError(f"Missing {len(expected)} recording results")
    summary, differences = [], []
    for ref in specs:
        subset = grouped[ref["split"], ref["method"]]
        n = sum(int(x["clips"]) for x in subset)
        if int(ref["clips"]) != n or int(ref["recordings"]) != len(subset):
            raise ValueError(f"Incorrect split counts in metrics.csv: {ref['split']}")
        result = {k: ref[k] for k in ("slide", "split", "clips", "recordings", "method", "input")}
        delta = {"split": ref["split"], "method": ref["method"]}
        for m in METRICS:
            k = "clip_" + m
            # Each clip, not each recording, has equal weight in the slide tables.
            v = math.fsum(float(x[m]) * int(x["clips"]) for x in subset) / n
            result[k] = f"{v:.4f}"
            delta[k] = f"{float(result[k]) - float(ref[k]):+.4f}"
        count = sum(int(x["kld_gt5"]) for x in subset)
        result["kld_gt5"] = str(count)
        delta["kld_gt5"] = count - int(ref["kld_gt5"])
        summary.append(result)
        differences.append(delta)
    return summary, differences


def verify():
    rows = read_csv(REFERENCE / "per_recording.csv")
    computed, _ = aggregate(rows)
    if computed != reference():
        raise ValueError("Published per-recording means disagree with metrics.csv")
    for run in ("objseg", "pg", "pg_w0"):
        history = read_csv(REFERENCE / "training" / f"{run}.csv")
        if [int(r["epoch"]) for r in history] != [1, 2, 3, 4, 5]:
            raise ValueError(f"Epoch sequence mismatch: {run}")
        for i, row in enumerate(history, 1):
            expected_lr = 1e-4
            if RUNS[run].cosine:
                expected_lr = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * i / 5)) / 2
            if not math.isclose(float(row["lr_end"]), expected_lr, abs_tol=1e-12):
                raise ValueError(f"Learning rate mismatch: {run} epoch {i}")
            if int(row["clips"]) != 6138 or int(row["recordings"]) != 5:
                raise ValueError(f"Invalid validation counts: {run} epoch {i}")
            if not all(math.isfinite(float(v)) for k, v in row.items() if k != "variant"):
                raise ValueError(f"Non-finite epoch statistics: {run}")
        if run == "objseg":
            objseg = next(r for r in computed if r["split"] == "main5" and r["method"] == "ObjSeg_ep5")
            for m in METRICS:
                if f"{float(history[-1]['clip_' + m]):.4f}" != objseg["clip_" + m]:
                    raise ValueError("ObjSeg epoch 5 validation mismatch")
    print(
        f"Verified 40 split entries, 15 epochs and {len(rows)} recording rows -> "
        f"{len(computed)} slide rows (12 methods x 2 validation sets)."
    )


def report(results: Path, out: Path, new_only=False, exact=False):
    rows = recording_metrics(results, new_only)
    summary, deltas = aggregate(rows, new_only)
    save_csv(out / "per_recording.csv", rows)
    save_csv(out / "metrics.csv", summary)
    save_csv(out / "delta_vs_reference.csv", deltas)
    mismatches = [
        (x["split"], x["method"]) for x, y in zip(summary, reference(new_only), strict=True) if x != y
    ]
    print(
        f"Computed {len(summary)} rows from per-clip results. "
        f"{len(mismatches)} differ at published precision. See {out / 'delta_vs_reference.csv'}"
    )
    if exact and mismatches:
        raise ValueError(f"Reference mismatch: {mismatches}")

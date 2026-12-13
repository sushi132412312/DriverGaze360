"""Verify archived DriverGaze360 ablation results and rebuild summary CSV tables.

Uses only the Python standard library. Reads from `results/` and writes
normalized tables to `results/tables/`.
"""

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUN_DIR = RESULTS / "batch-2"
COMP_DIR = RUN_DIR / "comparison"
OUT_DIR = RESULTS / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS = ["kld", "cc", "sim", "nss"]
PAIRED_KEYS = [f"{g}_{m}" for m in METRICS for g in ("A", "B")]


def write_csv(name: str, rows: list[dict]) -> None:
    out_path = OUT_DIR / name
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    manifest_path = RESULTS / "subset_manifest.json"
    expected_sha = (RUN_DIR / "subset.sha256").read_text(encoding="utf-8").strip()
    actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"SHA-256 mismatch: {actual_sha} != {expected_sha}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest["splits"]
    write_csv(
        "01_split.csv",
        [
            {
                "split": split_name,
                "recordings": len(info["recordings"]),
                "all_recordings": info["total_recordings"],
                "clips": info["selected_clips"],
                "all_clips": info["total_clips"],
                "percent": 100.0 * info["selected_clips"] / info["total_clips"],
            }
            for split_name, info in splits.items()
        ],
    )

    epochs: list[dict] = []
    for group in ("A", "B"):
        lines = (RUN_DIR / f"{group}.log").read_text(encoding="utf-8", errors="replace").splitlines()
        losses = [
            re.search(r"Epoch: (\d+), Train Loss: ([\d.e+-]+), Val Loss: ([\d.e+-]+)", line)
            for line in lines
            if "Train Loss:" in line
        ]
        metrics = [dict(re.findall(r"(\w+):\s*([-\d.]+)", line)) for line in lines if "Val metrics:" in line]
        assert len(losses) == len(metrics) == 5, f"Unexpected epoch count for group {group}"
        for idx, (loss_m, score_map) in enumerate(zip(losses, metrics)):
            assert loss_m is not None and int(loss_m.group(1)) == idx
            epochs.append(
                {
                    "group": group,
                    "epoch": idx + 1,
                    "train_loss": float(loss_m.group(2)),
                    "val_loss": float(loss_m.group(3)),
                    **{k: score_map.get(k, "") for k in METRICS + ["iou", "dice"]},
                }
            )
    write_csv("02_epochs.csv", epochs)

    with (COMP_DIR / "per_clip.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        for key in PAIRED_KEYS + ["delta_kld"]:
            row[key] = float(row[key])
            assert math.isfinite(row[key]), f"Non-finite value in {key}"
        assert abs(row["B_kld"] - row["A_kld"] - row["delta_kld"]) < 1e-7

    expected_clips = {
        (rec["path"].removeprefix("dataset/val/"), frame_idx + 16)
        for rec in splits["val"]["recordings"]
        for frame_idx in range(30, rec["frames"] - 16, 8)
    }
    actual_clips = {(r["recording"], int(r["frame"])) for r in rows}
    assert actual_clips == expected_clips
    assert len(rows) == len(expected_clips) == splits["val"]["selected_clips"] == 6138

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["recording"], []).append(row)
    assert len(grouped) == 5

    def summarize(name: str, items: list[dict]) -> dict:
        entry = {
            "recording": name,
            "n": len(items),
            "share_pct": len(items) * 100.0 / len(rows),
        }
        for m in METRICS:
            val_a = mean(x[f"A_{m}"] for x in items)
            val_b = mean(x[f"B_{m}"] for x in items)
            entry[f"A_{m}"] = val_a
            entry[f"B_{m}"] = val_b
            entry[f"delta_{m}"] = val_b - val_a
        entry["kld_better"] = sum(x["delta_kld"] < 0 for x in items)
        entry["median_delta_kld"] = median(x["delta_kld"] for x in items)
        return entry

    by_recording = [summarize(rec_name, items) for rec_name, items in sorted(grouped.items())]
    overall = summarize("all_clips", rows)
    write_csv("03_recordings.csv", by_recording + [overall])

    # Paper Table 6 values: (Attention, + AttObjSeg.)
    paper_ref = {
        "kld": (1.127, 1.067),
        "cc": (0.654, 0.667),
        "sim": (0.510, 0.515),
        "nss": (6.158, 6.309),
    }
    final_rows = []
    for m in METRICS:
        clip_a = overall[f"A_{m}"]
        clip_b = overall[f"B_{m}"]
        rec_a = mean(r[f"A_{m}"] for r in by_recording)
        rec_b = mean(r[f"B_{m}"] for r in by_recording)
        for ep_row in (epochs[4], epochs[9]):
            assert abs(float(ep_row[m]) - overall[f"{ep_row['group']}_{m}"]) < 6e-5
        final_rows.append(
            {
                "metric": m.upper(),
                "paper_A": paper_ref[m][0],
                "paper_B": paper_ref[m][1],
                "clip_A": clip_a,
                "clip_B": clip_b,
                "delta": clip_b - clip_a,
                "relative_pct": (clip_b - clip_a) * 100.0 / clip_a,
                "recording_A": rec_a,
                "recording_B": rec_b,
                "recording_delta": rec_b - rec_a,
            }
        )
    write_csv("04_final.csv", final_rows)

    case_specs = [
        ("case-04.png", "C004/004/001", 16518),
        ("case-03.png", "C004/004/001", 6702),
        ("worst-kld.png", "C009/002/001-3", 2774),
    ]
    case_rows = []
    max_delta_kld = max(r["delta_kld"] for r in rows)
    for img_name, rec_name, frame_num in case_specs:
        matches = [r for r in rows if r["recording"] == rec_name and int(r["frame"]) == frame_num]
        assert len(matches) == 1
        row = matches[0]
        assert (COMP_DIR / img_name).read_bytes().startswith(b"\x89PNG")
        if img_name.startswith("worst"):
            assert row["delta_kld"] == max_delta_kld
        case_rows.append({"image": img_name, **row})
    write_csv("05_cases.csv", case_rows)

    top_two_share = sum(sorted(r["share_pct"] for r in by_recording)[-2:])
    print(f"Verified SHA-256: {actual_sha}")
    print(f"Verified: {len(epochs)} epoch rows, {len(rows)} paired clips, {len(grouped)} recordings")
    print(
        f"B lower KLD: {overall['kld_better']}/{len(rows)} "
        f"({overall['kld_better'] * 100.0 / len(rows):.2f}%), "
        f"median delta KLD: {overall['median_delta_kld']:.4f}"
    )
    print(f"Top two recordings share: {top_two_share:.2f}%")


if __name__ == "__main__":
    main()

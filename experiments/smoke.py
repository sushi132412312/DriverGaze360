"""Offline end-to-end check with real networks and miniature synthetic recordings."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from .compact import CompactDG360Dataset
from .fast_train_pg import train
from .prepare import CSV, build_cache, frame_ids
from .protocol import CORE, RUNS, Recording

SMALL = (32, 160)


def make_sample(work: Path, device):
    """Create one 16-frame example per split, with distinct attended/all labels."""
    names = ("train29", "main5", "extra6")
    recs = {k: [Recording(f"C90{i}/001/001", 47, 1, k)] for i, k in enumerate(names, 1)}
    rng = np.random.default_rng(123)
    metadata = {}
    for i, (key, records) in enumerate(recs.items()):
        r = records[0]
        raw = work / "raw" / r.relative
        for sub in ("rgb", "saliency", "IS"):
            (raw / sub).mkdir(parents=True)
        with (raw / CSV).open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["Frame", "gaze_x", "gaze_y", "steer", "vel_x", "vel_y"])
            for frame in range(1, r.frames + 1):
                w.writerow([frame, 1350 + frame + 5 * i, 275, 0, 9, 0])
        for n in frame_ids(r)[0]:
            rgb = rng.integers(0, 256, (*SMALL, 3), dtype=np.uint8)
            cv2.imencode(".jpg", rgb)[1].tofile(raw / "rgb" / f"{n:06d}.jpg")
        sal = np.zeros(SMALL, dtype=np.uint8)
        sal[9:16, 30:40] = 240
        cv2.imencode(".jpg", sal)[1].tofile(raw / "saliency/000046.jpg")
        ins = np.zeros((*SMALL, 3), dtype=np.uint8)
        ins[5:19, 22:46] = (1, 0, 14)  # vehicle, OpenCV BGR
        ins[5:19, 110:130] = (2, 0, 12)  # pedestrian away from the gaze region
        cv2.imencode(".png", ins)[1].tofile(raw / "IS/000046.png")
        metadata[key] = [
            build_cache(
                work / "compact" / r.relative,
                r,
                raw / CSV,
                raw / "rgb",
                raw / "saliency",
                raw / "IS" if not i else None,
                device,
                96 if not i else 98,
                size=SMALL,
            )
        ]
    masks = {}
    for mode in ("all", "att"):
        ds = CompactDG360Dataset(work / "compact/train", [recs["train29"][0].name], mode, SMALL)
        sample = ds[0]
        masks[mode] = set(sample["ss"].unique().tolist())
        if sample["frame"] != 46 or tuple(sample["rgb"].shape) != (16, 3, *SMALL):
            raise RuntimeError("Unexpected synthetic clip layout")
    if masks != {"all": {0, 3, 5}, "att": {0, 5}}:
        raise RuntimeError(f"Object supervision mismatch: {masks}")
    return recs, metadata


def smoke(device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with TemporaryDirectory(prefix="dg360-smoke-") as temp:
        work = Path(temp)
        records, metadata = make_sample(work, device)
        for name in CORE:
            train(
                work,
                name,
                device,
                workers=0,
                cache_info=metadata,
                records=records,
                size=SMALL,
                pretrained=False,
                epochs=1,
                batch_size=1,
            )
            folder = work / "results" / RUNS[name].folder
            report = json.loads((folder / "final_summary.json").read_text(encoding="utf8"))
            expected = 55571934 if name == "objseg" else 55575070
            if report["params"] != expected or report["main5"]["train_batches"] != 1:
                raise RuntimeError(f"Unexpected {name} model or training batch count")
            for split in ("main5", "extra6"):
                if report[split]["clips"] != 1:
                    raise RuntimeError(f"{name}: validation clip lost")
            ckpt = torch.load(folder / "model_ep_0.pt", weights_only=True, map_location="cpu")
            if RUNS[name].gated:
                projection = ckpt["model"]["decoder.gated_og_mod.proj_conv.weight"]
                if torch.count_nonzero(projection) == 0:
                    raise RuntimeError("Gate projection did not receive an update")
            del ckpt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print("Smoke test passed: ObjSeg, PG (0.05), PG (0), one optimizer step and both evaluations each.")

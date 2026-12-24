"""Export A/B checkpoints and evaluate averages of complete PG training runs."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from models.drivergaze360_net import DriverGaze360
from models.drivergaze360_pg import DriverGaze360PG

from .compact import CompactDG360Dataset, data_loader, evaluate_model
from .protocol import MANIFEST, RUNS, VAL_SPLITS, digest, save_csv, save_json, splits

AVERAGES = {"avg3": [2, 3, 4], "avg5": [0, 1, 2, 3, 4]}
AB_RECIPES = {
    "A": {"ep4": [4], "avg5": AVERAGES["avg5"]},
    "B": {"ep4": [4], "ep0": [0], **AVERAGES},
}


def atomic_save(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_epochs(folder: Path, indices: list[int], run: str | None = None):
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"Missing or duplicate epochs: {indices}")
    states = []
    for i in indices:
        file = folder / f"model_ep_{i}.pt"
        if not file.is_file():
            raise FileNotFoundError(f"Required checkpoint missing: {file}")
        # Map large original optimizer states lazily. Only read model tensors.
        ckpt = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        if ckpt["epoch"] != i or (run is not None and ckpt["run"] != run):
            raise ValueError(f"Checkpoint epoch or recipe mismatch: {file}")
        states.append(ckpt["model"])
    return states


@torch.no_grad()
def average_into(model, states):
    """Average parameters in fp32. Take buffers from the first selected epoch."""
    named_buffers = set(dict(model.named_buffers()))
    target = model.state_dict()
    if not states or any(s.keys() != target.keys() for s in states):
        raise ValueError("Checkpoints and requested model have different keys")
    for name, dst in target.items():
        xs = [state[name] for state in states]
        if any(x.shape != dst.shape or x.dtype != dst.dtype for x in xs):
            raise ValueError(f"Incompatible checkpoint tensor: {name}")
        if len(xs) == 1 or name in named_buffers or not dst.is_floating_point():
            value = xs[0]
        else:
            value = torch.stack([x.float() for x in xs]).mean(0)
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
        dst.copy_(value)
    return model


def check_ab_runs(runs: Path):
    if (runs / "subset.sha256").read_text().strip() != digest(MANIFEST):
        raise ValueError("A/B training split differs from the extended experiment")
    for group in AB_RECIPES:
        for epoch in range(5):
            path = runs / f"repro_{group}" / f"model_ep_{epoch}.pt"
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing A/B checkpoint: {path}")


def export_ab(runs: Path, weights: Path):
    """Read the 10 original checkpoints and build the 6 inference files."""
    check_ab_runs(runs)
    for group, recipes in AB_RECIPES.items():
        heads = ["sal"] if group == "A" else ["sal", "ss"]
        model = DriverGaze360(heads=heads, pretrained=False).eval()
        states = load_epochs(runs / f"repro_{group}", list(range(5)))
        for name, indices in recipes.items():
            average_into(model, [states[i] for i in indices])
            file = weights / f"{group}_{name}.pt"
            atomic_save(
                {"model": model.state_dict(), "source_epochs_zero_based": indices, "group": group}, file
            )
            print(f"{file.name} from {indices}", flush=True)
        del states, model


def evaluate_averages(work: Path, run: str, device, workers: int, *, records=None, cache_info=None):
    spec = RUNS[run]
    run_dir = work / "results" / spec.folder
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cache_info is not None and cfg["cache"] != cache_info:
        raise ValueError("Cannot compare checkpoint averages against a different cache")
    if cfg["run"] != run or cfg["epochs"] != 5:
        raise ValueError("Averaging requires the matching five-epoch run")
    model = DriverGaze360PG(pretrained=False, pano_conv=spec.pano, gated_og=spec.gated).to(device).eval()
    recs = records or splits()
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    summaries = {}
    for recipe, indices in AVERAGES.items():
        average_into(model, load_epochs(run_dir, indices, run))
        summaries[recipe] = {}
        for split in VAL_SPLITS:
            ds = CompactDG360Dataset(
                work / "compact/val", [r.name for r in recs[split]], size=tuple(cfg["size"])
            )
            summary, rows = evaluate_model(
                model,
                data_loader(ds, device, workers),
                device,
                save_cases_dir=figures if split == "main5" else None,
                tag=f"{spec.folder}_{recipe}",
            )
            summaries[recipe][split] = summary
            save_csv(run_dir / f"soup_{recipe}_{split}_per_clip.csv", rows)
            print(f"{run} {recipe} {split} KLD {summary['clip_kld']:.4f} NSS {summary['clip_nss']:.4f}")
    save_json(run_dir / "soup_summary.json", summaries)

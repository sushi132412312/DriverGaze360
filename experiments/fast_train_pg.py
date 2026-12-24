"""Single-device ObjSeg and PG training with the schedules used in the report."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from tqdm import tqdm

from losses import Criterion
from models.drivergaze360_pg import DriverGaze360PG
from utils.data import valid_gaze_samples

from .averaging import atomic_save
from .compact import CompactDG360Dataset, data_loader, evaluate_model
from .protocol import RUNS, SIZE, VAL_SPLITS, save_csv, save_json, splits


def build_model(spec, device, pretrained=True):
    return DriverGaze360PG(
        heads=("sal", "ss"), pretrained=pretrained, pano_conv=spec.pano, gated_og=spec.gated
    ).to(device)


def training_state(model, spec, device, batches, epochs, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = None
    if spec.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs * batches,
            eta_min=1e-6,
        )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = Criterion(w_sal=1, w_ss=1, w_nss=spec.w_nss, w_cc=1, w_kld=1, w_mse=0).to(device)
    return optimizer, scheduler, scaler, criterion


def train_one_epoch(model, loader, state, device, tag):
    optimizer, scheduler, scaler, criterion = state
    model.train()
    loss_sum = 0.0
    batches = valid_clips = skipped_updates = 0
    for batch in tqdm(loader, desc=tag):
        sal_gt = batch["sal"].to(device, non_blocking=True)
        fix_gt = batch["fix"].to(device, non_blocking=True)
        valid = valid_gaze_samples(sal_gt, fix_gt)
        vc = int(valid.sum().item())
        if not vc:
            continue
        valid_cpu = valid.cpu()
        rgb = batch["rgb"][valid_cpu].to(device, non_blocking=True)
        gts = {
            "sal": sal_gt[valid],
            "ss": batch["ss"][valid_cpu].to(device, non_blocking=True),
        }
        fix_gt = fix_gt[valid]
        weights = torch.ones(vc, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            preds = model(rgb)
        preds_f = {k: v.float() for k, v in preds.items()}
        losses = criterion(gts=gts, preds=preds_f, fixation=fix_gt, weights=weights)
        # The historical trainer scales the mean criterion by the number of valid clips.
        loss = vc * losses["loss"]
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite loss in {tag}, batch {batches + 1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped_updates += int(scaler.get_scale() < scale)
        if scheduler is not None:
            # The reported PG runs used the valid-batch clock, even on AMP overflow.
            scheduler.step()
        loss_sum += loss_value
        valid_clips += vc
        batches += 1
    if not batches or batches == skipped_updates:
        raise RuntimeError(f"No optimizer updates in {tag}")
    return {
        "train_loss": loss_sum / batches,
        "valid_clips": valid_clips,
        "train_batches": batches,
        "amp_skipped_updates": skipped_updates,
    }


def save_state(folder, epoch, state, logs, device):
    optimizer, scheduler, scaler, _ = state
    atomic_save(
        {
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict(),
            "logs": logs,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        },
        folder / "last_state.pt",
    )


def restore(folder, run, model, state, device):
    optimizer, scheduler, scaler, _ = state
    saved = torch.load(folder / "last_state.pt", map_location="cpu", weights_only=True)
    epoch = saved["epoch"]
    for i in range(epoch + 1):
        if not (folder / f"model_ep_{i}.pt").is_file():
            raise FileNotFoundError(f"Missing checkpoint {i} in {folder}")
    ckpt = torch.load(folder / f"model_ep_{epoch}.pt", map_location="cpu", weights_only=True)
    if ckpt["run"] != run or ckpt["epoch"] != epoch or len(saved["logs"]) != epoch + 1:
        raise ValueError("Model and optimizer checkpoints do not match")
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    torch.set_rng_state(saved["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
    return saved["logs"]


def train(
    work: Path,
    run: str,
    device,
    workers: int,
    cache_info: dict,
    resume=False,
    *,
    records=None,
    size=SIZE,
    pretrained=True,
    epochs=5,
    batch_size=2,
):
    """Run a named recipe. Nonstandard sizes and random initialization are for offline tests."""
    spec = RUNS[run]
    seed, lr = 123, 1e-4
    records = records or splits()
    folder = work / "results" / spec.folder
    cfg = {
        "run": run,
        "recipe": asdict(spec),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "workers": workers,
        "size": list(size),
        "pretrained": pretrained,
        "device": str(device),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cache": cache_info,
    }
    cfg_path = folder / "config.json"
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise FileExistsError(f"{folder} is not empty. Use --resume or a new work directory.")
        if not cfg_path.exists() or json.loads(cfg_path.read_text(encoding="utf8")) != cfg:
            raise ValueError(f"Run settings or cache changed in {folder}. Use a new work directory.")
        if (folder / "final_summary.json").is_file():
            required = [f"model_ep_{i}.pt" for i in range(epochs)]
            required += ["epochs.csv", "main5_per_clip.csv", "extra6_per_clip.csv"]
            if all((folder / name).is_file() for name in required):
                print(f"Completed run: {run}. Reusing checkpoints.")
                return
    save_json(cfg_path, cfg)
    has_state = (folder / "last_state.pt").exists()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    datasets = {}
    for key, recs in records.items():
        mode = spec.mask if key == "train29" else "none"
        ds = CompactDG360Dataset(
            work / "compact" / recs[0].partition, [r.name for r in recs], ss_mode=mode, size=size
        )
        if len(ds) != sum(r.clips for r in recs):
            raise ValueError(f"Clip count mismatch in {key}")
        datasets[key] = ds
    train_dl = data_loader(datasets["train29"], device, workers, batch_size, shuffle=True, persistent=True)
    main5_dl = data_loader(datasets["main5"], device, workers, batch_size, persistent=True)
    extra6_dl = data_loader(datasets["extra6"], device, workers, batch_size)

    model = build_model(spec, device, pretrained=pretrained and not has_state)
    n_params = sum(p.numel() for p in model.parameters())
    state = training_state(model, spec, device, len(train_dl), epochs, lr)
    print(
        f"{run}: {n_params:,} parameters, masks={spec.mask}, cosine={spec.cosine}, "
        f"gated={spec.gated}, pano={spec.pano}, w_nss={spec.w_nss}",
        flush=True,
    )
    logs = restore(folder, run, model, state, device) if has_state else []
    if logs and workers:
        # Persistent iterators normally reuse their worker seed after epoch one.
        # On restart, draw the replacement workers' base seeds independently,
        # leaving the restored global RNG for RandomSampler and stochastic depth.
        for loader in (train_dl, main5_dl):
            loader.generator = torch.Generator().manual_seed(seed)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    if len(logs) == epochs:
        save_csv(folder / "epochs.csv", logs)
        if not (folder / "main5_per_clip.csv").is_file():
            _, rows = evaluate_model(model, main5_dl, device, figures, tag=f"{spec.label}_ep{epochs}")
            save_csv(folder / "main5_per_clip.csv", rows)
    for epoch in range(len(logs), epochs):
        start = time.perf_counter()
        stats = train_one_epoch(model, train_dl, state, device, f"{run} {epoch + 1}/{epochs}")
        seconds = round(time.perf_counter() - start, 1)
        atomic_save(
            {"model": model.state_dict(), "epoch": epoch, "run": run}, folder / f"model_ep_{epoch}.pt"
        )
        final = epoch + 1 == epochs
        main, rows = evaluate_model(
            model, main5_dl, device, figures if final else None, tag=f"{spec.label}_ep{epoch + 1}"
        )
        row = {
            "variant": run,
            "epoch": epoch + 1,
            **stats,
            "train_sec": seconds,
            "lr_end": state[0].param_groups[0]["lr"],
            **main,
        }
        logs.append(row)
        save_csv(folder / "epochs.csv", logs)
        if final:
            save_csv(folder / "main5_per_clip.csv", rows)
        save_state(folder, epoch, state, logs, device)
        print(
            f"{run} epoch {epoch + 1}: loss {stats['train_loss']:.4f}, main5 KLD {main['clip_kld']:.4f}, "
            f"NSS {main['clip_nss']:.4f}, AMP skipped {stats['amp_skipped_updates']}",
            flush=True,
        )
    extra, rows = evaluate_model(model, extra6_dl, device, tag=f"{run}_extra6")
    save_csv(folder / "extra6_per_clip.csv", rows)
    save_json(
        folder / "final_summary.json",
        {
            "run": run,
            "params": n_params,
            VAL_SPLITS[0]: logs[-1],
            VAL_SPLITS[1]: extra,
        },
    )
    print(f"{run} extra6 KLD {extra['clip_kld']:.4f}, NSS {extra['clip_nss']:.4f}", flush=True)

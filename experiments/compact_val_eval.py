"""Compact-cache A/B evaluation, checkpoint averaging, state priors and temporal controls."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.drivergaze360_net import DriverGaze360
from utils.data import valid_gaze_samples
from utils.metrics import Metrics

from .averaging import export_ab
from .compact import HIST_CASES, CompactDG360Dataset, data_loader, score_maps_exact
from .gpu_shared_benchmark import forward_shared
from .priors import fit
from .protocol import METRICS, VAL_SPLITS, splits


def prob_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B = x.shape[0]
    flat = x.float().view(B, -1)
    flat = flat - flat.min(dim=1, keepdim=True).values
    flat = flat / (flat.sum(dim=1, keepdim=True) + eps)
    return flat.view_as(x)


def spatial_entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = p.view(p.shape[0], -1).clamp(min=eps)
    return -(flat * flat.log()).sum(dim=1)


def load_available_models(weights_dir: Path, device: torch.device):
    specs = [
        ("A_ep4", ["sal"], "A_ep4.pt"),
        ("A_avg5", ["sal"], "A_avg5.pt"),
        ("B_ep4", ["sal", "ss"], "B_ep4.pt"),
        ("B_ep0", ["sal", "ss"], "B_ep0.pt"),
        ("B_avg5", ["sal", "ss"], "B_avg5.pt"),
        ("B_avg3", ["sal", "ss"], "B_avg3.pt"),
    ]
    models = {}
    for name, heads, fname in specs:
        p = weights_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing baseline checkpoint: {p}")
        m = DriverGaze360(heads=heads, pretrained=False).to(device).eval()
        sd = torch.load(p, map_location="cpu", weights_only=True, mmap=True)["model"]
        m.load_state_dict(sd, strict=True)
        models[name] = m
        print(f"Loaded {name} from {fname}", flush=True)
    return models


def save_case_panel(
    out_png: Path, rec: str, frame: int, rgb_last: torch.Tensor, gt: torch.Tensor, panels: list
):
    mean = rgb_last.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = rgb_last.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    img = (rgb_last * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    items = [("Final RGB", None), ("GT Attention", gt.squeeze().numpy())] + panels
    rows_n = math.ceil(len(items) / 2)
    fig, axes = plt.subplots(rows_n, 2, figsize=(14, 2.1 * rows_n), layout="constrained")
    for ax, (title, m) in zip(axes.flat, items, strict=False):
        ax.imshow(img)
        if m is not None:
            span = m.max() - m.min()
            mv = (m - m.min()) / span if span > 0 else m * 0
            ax.imshow(mv, cmap="inferno", vmin=0, vmax=1, alpha=0.75 * (mv > 0))
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(items) :]:
        ax.set_axis_off()
    fig.suptitle(f"{rec} | frame {frame:06d}", fontsize=11)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def run_split(
    split_name: str,
    recordings: list[str],
    compact_val: Path,
    models: dict,
    priors_np,
    out_dir: Path,
    device: torch.device,
    workers: int,
    size=(224, 1120),
):
    metrics = Metrics()
    cond_priors = prob_normalize(
        torch.tensor(priors_np["conditional"], dtype=torch.float32, device=device).unsqueeze(1)
    ).squeeze(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    all_rows = []
    method_order = None

    for rec in recordings:
        ds = CompactDG360Dataset(compact_val, [rec], size=size, include_state=True)
        loader = data_loader(ds, device, workers)
        prior_count = len(all_rows)

        ema_b4 = None
        cema_b4, cema_b4_H = None, None
        cema_b5, cema_b5_H = None, None

        for batch in tqdm(loader, desc=f"{split_name}:{rec}"):
            sal_gt = batch["sal"].to(device, non_blocking=True)
            fix_gt = batch["fix"].to(device, non_blocking=True)
            valid = valid_gaze_samples(sal_gt, fix_gt)
            if not valid.any():
                continue
            valid_cpu = valid.cpu()
            rgb = batch["rgb"][valid_cpu].to(device, non_blocking=True)
            sal_gt = sal_gt[valid]
            fix_gt = fix_gt[valid]
            frames = batch["frame"][valid_cpu].tolist()
            groups = batch["group"][valid_cpu].tolist()

            preds, ss_fg = {}, {}
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                for mname, model in models.items():
                    out = forward_shared(model, rgb)
                    preds[mname] = out["sal"].float()
                    if "ss" in out and mname in ("B_ep4", "B_avg5"):
                        probs = F.softmax(out["ss"].float(), dim=1)
                        ss_fg[mname] = (1.0 - probs[:, 0:1]).clamp(0.0, 1.0)

            candidates = dict(preds)
            if "B_ep4" in preds:
                p_b4 = prob_normalize(preds["B_ep4"])
                p_prior = torch.stack([cond_priors[g] for g in groups], dim=0).unsqueeze(1)
                p_hard = p_b4.clone()
                p_soft12 = p_b4.clone()
                for bi, g in enumerate(groups):
                    if g == 12:
                        p_hard[bi] = p_prior[bi]
                        p_soft12[bi] = 0.85 * p_b4[bi] + 0.15 * p_prior[bi]
                candidates["B_prior_hard12"] = p_hard
                candidates["B_prior_soft12"] = p_soft12
                candidates["B_prior_softAll"] = 0.85 * p_b4 + 0.15 * p_prior

                out_e4, out_c4 = [], []
                for bi in range(p_b4.shape[0]):
                    cur4 = p_b4[bi : bi + 1]
                    H4 = spatial_entropy(cur4)
                    if ema_b4 is None:
                        ema_b4 = cur4
                        cema_b4, cema_b4_H = cur4, H4
                    else:
                        ema_b4 = 0.75 * cur4 + 0.25 * ema_b4
                        a4 = (0.45 * H4 / (H4 + cema_b4_H + 1e-8)).clamp(0.10, 0.40)
                        cema_b4 = (1.0 - a4) * cur4 + a4 * cema_b4
                        cema_b4_H = spatial_entropy(cema_b4)
                    out_e4.append(ema_b4)
                    out_c4.append(cema_b4)
                candidates["B_ep4_ema"] = torch.cat(out_e4, dim=0)
                candidates["B_ep4_cema"] = torch.cat(out_c4, dim=0)

                if "B_ep0" in preds:
                    candidates["B_ens04"] = 0.5 * prob_normalize(preds["B_ep0"]) + 0.5 * p_b4

            if "B_avg5" in preds:
                p_b5 = prob_normalize(preds["B_avg5"])
                out_c5 = []
                for bi in range(p_b5.shape[0]):
                    cur5 = p_b5[bi : bi + 1]
                    H5 = spatial_entropy(cur5)
                    if cema_b5 is None:
                        cema_b5, cema_b5_H = cur5, H5
                    else:
                        a5 = (0.45 * H5 / (H5 + cema_b5_H + 1e-8)).clamp(0.10, 0.40)
                        cema_b5 = (1.0 - a5) * cur5 + a5 * cema_b5
                        cema_b5_H = spatial_entropy(cema_b5)
                    out_c5.append(cema_b5)
                candidates["B_avg5_cema"] = torch.cat(out_c5, dim=0)

                if "B_avg5" in ss_fg:
                    agree = (p_b5 * ss_fg["B_avg5"]).flatten(1).sum(dim=1)
                    gated = []
                    for bi in range(p_b5.shape[0]):
                        ag = float(agree[bi].item())
                        gamma = 1.15 if ag > 0.35 else (0.85 if ag < 0.10 else 1.0)
                        gated.append(p_b5[bi : bi + 1].clamp(min=1e-12) ** gamma)
                    candidates["B_avg5_gated"] = torch.cat(gated, dim=0)

            if method_order is None:
                method_order = list(candidates.keys())

            scored = {
                k: score_maps_exact(metrics, v, sal_gt, fix_gt).cpu().numpy() for k, v in candidates.items()
            }
            for bi, fr in enumerate(frames):
                row = {"recording": rec, "frame": fr, "group": groups[bi]}
                for k in method_order:
                    for mi, m in enumerate(METRICS):
                        row[f"{k}_{m}"] = float(scored[k][bi, mi])
                all_rows.append(row)

                if (rec, fr) in HIST_CASES:
                    tag = HIST_CASES[(rec, fr)]
                    panels = []
                    for pk in ["A_ep4", "B_ep4", "B_avg5", "B_avg5_cema"]:
                        if pk in candidates:
                            panels.append(
                                (
                                    f"{pk} | KLD {row[f'{pk}_kld']:.3f} SIM {row[f'{pk}_sim']:.3f} NSS {row[f'{pk}_nss']:.2f}",
                                    candidates[pk][bi].cpu().squeeze().numpy(),
                                )
                            )
                    save_case_panel(
                        fig_dir / f"{tag}.png", rec, fr, rgb[bi, -1].cpu(), sal_gt[bi].cpu(), panels
                    )

        if len(all_rows) - prior_count != len(ds):
            raise ValueError(f"Skipped validation clips: {rec}")

    if not all(math.isfinite(r[f"{k}_{m}"]) for r in all_rows for k in method_order for m in METRICS):
        raise ValueError(f"Non-finite scores in {split_name}")
    per_clip_path = out_dir / f"{split_name}_per_clip.csv"
    with per_clip_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    recs = sorted({r["recording"] for r in all_rows})
    summary = []
    for k in method_order:
        ent = {"split": split_name, "method": k, "clips": len(all_rows), "recordings": len(recs)}
        for m in METRICS:
            field = f"{k}_{m}"
            ent[f"clip_{m}"] = float(np.mean([r[field] for r in all_rows]))
            rec_means = [np.mean([r[field] for r in all_rows if r["recording"] == rc]) for rc in recs]
            ent[f"rec_{m}"] = float(np.mean(rec_means))
        ent["kld_gt5"] = sum(r[f"{k}_kld"] > 5.0 for r in all_rows)
        summary.append(ent)

    with (out_dir / f"{split_name}_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n=== {split_name} SUMMARY ({len(all_rows)} clips, {len(recs)} recs) ===", flush=True)
    for s in summary:
        print(
            f"  {s['method']:16s} | KLD={s['clip_kld']:.4f}(r {s['rec_kld']:.4f}) CC={s['clip_cc']:.4f} SIM={s['clip_sim']:.4f} NSS={s['clip_nss']:.4f}(r {s['rec_nss']:.4f}) | >5:{s['kld_gt5']}",
            flush=True,
        )


def baselines(work: Path, runs: Path | None, device, workers: int):
    """Use one set of training priors for both splits. Reset temporal state per recording."""
    weights = work / "weights"
    if runs is not None:
        export_ab(runs, weights)
    fit(work / "compact", work / "priors")
    models = load_available_models(weights, device)
    recordings = splits()
    with np.load(work / "priors/priors.npz", allow_pickle=False) as priors:
        for split in VAL_SPLITS:
            run_split(
                split,
                [r.name for r in recordings[split]],
                work / "compact/val",
                models,
                priors,
                work / "results/zero_retrain",
                device,
                workers,
            )

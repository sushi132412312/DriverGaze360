"""Compact frame loading, score calculation and qualitative examples."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_image
from torchvision.transforms import v2
from tqdm import tqdm

from models.drivergaze360_pg import DriverGaze360PG
from utils.data import valid_gaze_samples
from utils.metrics import Metrics

from .protocol import METRICS, SIZE, SPEED_BINS, STEER_BINS

HIST_CASES = {
    ("C004/004/001", 16518): "case-04_pos",
    ("C004/004/001", 6702): "case-03_neg",
    ("C009/002/001-3", 2774): "worst-kld",
}


def score_maps_exact(metrics: Metrics, pred: torch.Tensor, truth: torch.Tensor, fixation: torch.Tensor):
    p = pred.float().clone()
    t = truth.float().clone()
    sim = metrics.sim(p, t)
    return torch.stack(
        [
            metrics.kld(p, t),
            metrics.cc(p, t),
            sim,
            metrics.nss(p, fixation.float()),
        ],
        dim=1,
    )


class CompactDG360Dataset(Dataset):
    """Reads pre-resized 224x1120 rgb, saliency, optional ss_att/ss_all masks on CPU workers."""

    def __init__(
        self, split_root: Path, recordings: list[str], ss_mode: str = "none", size=SIZE, include_state=False
    ):
        if ss_mode not in ("none", "att", "all"):
            raise ValueError(f"Unknown supervision mode {ss_mode}")
        self.size = size
        self.include_state = include_state
        self.state_by_rec = []
        self.split_root = split_root
        self.recordings = recordings
        self.ss_mode = ss_mode
        self.samples = []
        self.gaze_by_rec = []
        self.len_by_rec = []

        for r_idx, rec in enumerate(recordings):
            rec_dir = split_root / rec
            df = pd.read_csv(rec_dir / "sim_gaze_df.csv")
            n = len(df)
            if self.include_state:
                steer = df["steer"].to_numpy(dtype=np.float64)
                speed = np.hypot(
                    df["vel_x"].to_numpy(dtype=np.float64), df["vel_y"].to_numpy(dtype=np.float64)
                )
                self.state_by_rec.append((steer, speed))
            self.len_by_rec.append(n)
            self.gaze_by_rec.append(df[["gaze_x", "gaze_y"]].to_numpy(dtype=np.float64))
            for start in range(30, n - 16, 8):
                self.samples.append((r_idx, start))

        self.rgb_norm = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.gt_norm = v2.ToDtype(torch.float32, scale=True)

    def __len__(self):
        return len(self.samples)

    def _make_fix(self, r_idx: int, start: int) -> torch.Tensor:
        H, W = self.size
        gaze = self.gaze_by_rec[r_idx]
        n = self.len_by_rec[r_idx]
        xy = gaze[start : min(n, start + 32)]
        x = np.rint(xy[:, 0] * (W / 6400.0)).astype(np.int64)
        y = np.rint(xy[:, 1] * (H / 720.0)).astype(np.int64)
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        mask = torch.zeros((1, H, W), dtype=torch.float32)
        mask[0, y[valid], x[valid]] = 1.0
        return mask

    def __getitem__(self, idx):
        r_idx, start = self.samples[idx]
        rec = self.recordings[r_idx]
        rec_dir = self.split_root / rec
        rgb_dir = rec_dir / "rgb_224"
        frames = [
            decode_image(str(rgb_dir / f"{i + 1:06d}.jpg"), mode="RGB") for i in range(start, start + 16)
        ]
        rgb = self.rgb_norm(torch.stack(frames))

        sal_path = rec_dir / "sal_224" / f"{start + 16:06d}.png"
        sal = self.gt_norm(decode_image(str(sal_path), mode="GRAY"))
        fix = self._make_fix(r_idx, start)

        item = {"rgb": rgb, "sal": sal, "fix": fix, "rec": rec, "frame": start + 16}
        if self.include_state:
            steer, speed = self.state_by_rec[r_idx]
            st = float(steer[start : start + 16].mean())
            sp = float(speed[start : start + 16].mean())
            item["group"] = int(
                np.searchsorted(STEER_BINS, st, side="left")
                + 5 * np.searchsorted(SPEED_BINS, sp, side="left")
            )
        if self.ss_mode in ("att", "all"):
            ss_dir = rec_dir / ("ss_att_224" if self.ss_mode == "att" else "ss_all_224")
            ss = decode_image(str(ss_dir / f"{start + 16:06d}.png"), mode="GRAY").squeeze(0).long()
            item["ss"] = ss
        return item


def data_loader(dataset, device, workers, batch_size=2, shuffle=False, persistent=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=bool(workers and persistent),
    )


def save_gate_figure(
    out_png: Path,
    rec: str,
    frame: int,
    rgb_last: torch.Tensor,
    gt: torch.Tensor,
    sal_pred: torch.Tensor,
    ss_pred: torch.Tensor,
    gate: torch.Tensor | None,
    title: str,
):
    mean = rgb_last.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = rgb_last.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    img = (rgb_last * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    panels = [
        ("Final RGB", None, None, 1),
        ("GT Attention", gt.squeeze().numpy(), "inferno", 1),
        (f"{title} Pred Attention", sal_pred.squeeze().numpy(), "inferno", 1),
        (f"{title} Pred Objects", ss_pred.argmax(0).numpy(), "tab10", 9),
    ]
    if gate is not None:
        g_np = gate.squeeze().numpy()
        panels.append((f"Gated-OG Spatial Gate (mean={g_np.mean():.3f})", g_np, "viridis", 1))
    rows_n = math.ceil(len(panels) / 2)
    fig, axes = plt.subplots(rows_n, 2, figsize=(14, 2.2 * rows_n), layout="constrained")
    for ax, (cap, m, cmap, vmax) in zip(axes.flat, panels, strict=False):
        ax.imshow(img)
        if m is not None:
            if cmap == "inferno":
                span = m.max() - m.min()
                m = (m - m.min()) / span if span > 0 else m * 0
                ax.imshow(m, cmap=cmap, vmin=0, vmax=1, alpha=0.75 * (m > 0))
            elif cmap == "viridis":
                ax.imshow(m, cmap=cmap, vmin=0, vmax=1, alpha=0.65)
            else:
                ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, alpha=0.70 * (m > 0))
        ax.set_title(cap, fontsize=9)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_axis_off()
    fig.suptitle(f"{title} | {rec} | frame {frame:06d}", fontsize=11)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def evaluate_model(
    model: DriverGaze360PG,
    loader: DataLoader,
    device: torch.device,
    save_cases_dir: Path | None = None,
    tag: str = "",
):
    model.eval()
    metrics = Metrics()
    rows = []
    use_gate = model.decoder.gated_og
    for batch in tqdm(loader, desc=f"Eval {tag}"):
        sal_gt = batch["sal"].to(device, non_blocking=True)
        fix_gt = batch["fix"].to(device, non_blocking=True)
        valid = valid_gaze_samples(sal_gt, fix_gt)
        if not valid.any():
            continue
        valid_cpu = valid.cpu()
        rgb = batch["rgb"][valid_cpu].to(device, non_blocking=True)
        sal_gt = sal_gt[valid]
        fix_gt = fix_gt[valid]
        recs = [r for r, ok in zip(batch["rec"], valid_cpu.tolist(), strict=True) if ok]
        frames = [int(f) for f, ok in zip(batch["frame"].tolist(), valid_cpu.tolist(), strict=True) if ok]

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(rgb, return_gate=use_gate)
        sal_p = out["sal"].float()
        scores = score_maps_exact(metrics, sal_p, sal_gt, fix_gt).cpu().numpy()

        for i in range(len(frames)):
            r = {"recording": recs[i], "frame": frames[i]}
            for mi, m in enumerate(METRICS):
                r[m] = float(scores[i, mi])
            rows.append(r)
            if save_cases_dir is not None and (recs[i], frames[i]) in HIST_CASES:
                cname = HIST_CASES[(recs[i], frames[i])]
                gate_i = out["gate"][i].float().cpu() if use_gate else None
                save_gate_figure(
                    save_cases_dir / f"{tag}_{cname}.png",
                    recs[i],
                    frames[i],
                    rgb[i, -1].cpu(),
                    sal_gt[i].cpu(),
                    sal_p[i].cpu(),
                    out["ss"][i].float().cpu(),
                    gate_i,
                    tag,
                )

    if not rows or len(rows) != len(loader.dataset):
        raise ValueError(f"Expected {len(loader.dataset)} valid clips in {tag}, scored {len(rows)}")
    if not all(math.isfinite(r[m]) for r in rows for m in METRICS):
        raise ValueError(f"Non-finite scores in {tag}")
    recs_unique = sorted({r["recording"] for r in rows})
    summary = {
        "clips": len(rows),
        "recordings": len(recs_unique),
        "kld_gt5": sum(r["kld"] > 5.0 for r in rows),
    }
    for m in METRICS:
        summary[f"clip_{m}"] = float(np.mean([r[m] for r in rows]))
        rec_means = [np.mean([r[m] for r in rows if r["recording"] == rc]) for rc in recs_unique]
        summary[f"rec_{m}"] = float(np.mean(rec_means))
    return summary, rows

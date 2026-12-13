"""Evaluate the two epoch-5 checkpoints on exactly the same validation clips."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

import matplotlib
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.prepare_repro_subset import MANIFEST, check

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("LOCAL_RANK", "0")
from dataset.dataset import DG360Dataset
from models.drivergaze360_net import DriverGaze360
from utils.data import valid_gaze_samples
from utils.metrics import Metrics


METRICS = ("kld", "cc", "sim", "nss")


def load_model(path, heads, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 4:
        raise ValueError(f"{path} is not a checkpoint after epoch 5")
    model = DriverGaze360(heads=heads, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.eval().to(device)


def score_maps(metrics, prediction, truth, fixation):
    prediction, truth = prediction.clone(), truth.clone()
    # Metrics.forward applies SIM's in-place normalization before the other metrics.
    sim = metrics.sim(prediction, truth)
    return torch.stack([
        metrics.kld(prediction, truth),
        metrics.cc(prediction, truth),
        sim,
        metrics.nss(prediction, fixation),
    ], dim=1)


def write_case(path, row, frames, title):
    rgb, label, sal_a, sal_b, seg_label, seg_b = frames
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    image = (rgb * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    figure, axes = plt.subplots(3, 2, figsize=(14, 5.4), layout="constrained")
    panels = (
        ("Final RGB frame", None, None, 0),
        ("Ground truth attention", label, "inferno", 1),
        (f'A · Attention only · KLD {row["A_kld"]:.3f}', sal_a, "inferno", 1),
        (f'B · Attention + attended objects · KLD {row["B_kld"]:.3f}', sal_b, "inferno", 1),
        ("Ground truth attended objects", seg_label, "tab10", 9),
        ("B · Predicted attended objects", seg_b, "tab10", 9),
    )
    for axis, (caption, mask, color, top) in zip(axes.flat, panels):
        axis.imshow(image)
        if mask is not None:
            mask = mask.squeeze().numpy()
            if color == "inferno":
                span = mask.max() - mask.min()
                mask = (mask - mask.min()) / span if span > 0 else mask * 0
            axis.imshow(mask, cmap=color, vmin=0, vmax=top, alpha=0.75 * (mask > 0))
        axis.set_title(caption, fontsize=9)
        axis.set_axis_off()
    figure.suptitle(f'{title} | {row["recording"]} | frame {row["frame"]:06d}', fontsize=11)
    figure.savefig(path, dpi=150)
    plt.close(figure)


@torch.inference_mode()
def evaluate(dataset, model_a, model_b, device):
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    metrics = Metrics()
    target_indices = [(2 * index + 1) * len(dataset) // 10 for index in range(5)]
    next_case = 0
    report = []
    examples = []
    worst = None
    for batch in tqdm(loader, desc="Paired validation"):
        truth = batch["gts"]["sal"]
        fixation = batch["fixation"]
        valid = valid_gaze_samples(truth, fixation)
        if not valid.any():
            continue
        rgb = batch["rgb"][valid]
        truth, fixation = truth[valid], fixation[valid]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            a, b = model_a(rgb), model_b(rgb)
        scores_a = score_maps(metrics, a["sal"].float(), truth, fixation).cpu()
        scores_b = score_maps(metrics, b["sal"].float(), truth, fixation).cpu()
        if not torch.isfinite(scores_a).all() or not torch.isfinite(scores_b).all():
            raise ValueError("Non-finite validation metric. Check both training logs before comparing.")

        ids = batch["idx"][valid].flatten().tolist()
        seg_labels = batch["gts"]["ss"][valid]
        for index, clip_id in enumerate(ids):
            record_id, first_frame = dataset.samples[clip_id]
            name = Path(dataset.data_paths[record_id]).relative_to(dataset.dataset_path).as_posix()
            last_frame = first_frame + (dataset.clip_len - 1) * dataset.frame_stride + 1
            row = {"recording": name, "frame": last_frame}
            row.update({f"A_{key}": value for key, value in zip(METRICS, scores_a[index].tolist())})
            row.update({f"B_{key}": value for key, value in zip(METRICS, scores_b[index].tolist())})
            row["delta_kld"] = row["B_kld"] - row["A_kld"]
            report.append(row)
            is_example = next_case < len(target_indices) and clip_id >= target_indices[next_case]
            is_worst = worst is None or row["delta_kld"] > worst[0]["delta_kld"]
            if is_example or is_worst:
                frames = (
                    rgb[index, -1].cpu(), truth[index].cpu(),
                    a["sal"][index].float().cpu(), b["sal"][index].float().cpu(),
                    seg_labels[index].cpu(), b["ss"][index].argmax(0).cpu(),
                )
                if is_example:
                    examples.append((row, frames))
                    next_case += 1
                if is_worst:
                    worst = (row, frames)
    if not report:
        raise ValueError("The validation subset contains no clips with both valid saliency and fixation.")
    return report, examples, worst


def write_report(out, manifest, dataset, report, examples, worst, training_batch_size=4):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_clip.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    lines = [
        "# DriverGaze360 子集消融对比（第 5 轮）",
        "",
        f'数据版本 `{manifest["revision"]}`，训练 batch size {training_batch_size}。',
        "",
        "，".join(
            f'{name} {data["selected_clips"]:,}/{data["total_clips"]:,}'
            f'（{data["selected_clips"] / data["total_clips"]:.2%}）'
            for name, data in manifest["splits"].items()
        ) + f"。两组均评估了 **{len(report)} / {len(dataset)}** 个验证片段。",
        "",
        "| 指标 | A 仅注意力 | B 联合监督 | B − A |",
        "|---|---:|---:|---:|",
    ]
    for name in METRICS:
        a = sum(row[f"A_{name}"] for row in report) / len(report)
        b = sum(row[f"B_{name}"] for row in report) / len(report)
        direction = "↓" if name == "kld" else "↑"
        lines.append(f"| {name.upper()} {direction} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
    lines += ["", "## 验证集对照图", ""]
    for index, (row, frames) in enumerate(
        (example for example in examples if example[0] is not worst[0]), start=1
    ):
        filename = f"case-{index:02d}.png"
        write_case(out / filename, row, frames, "Validation example")
        lines.append(f'- [{row["recording"]} / {row["frame"]:06d}]({filename})')
    row, frames = worst
    title = "Largest KLD increase" if row["delta_kld"] > 0 else "Smallest KLD improvement"
    write_case(out / "worst-kld.png", row, frames, title)
    lines.append(f'- [B − A 最大的 KLD 样本](worst-kld.png)，差值 {row["delta_kld"]:+.4f}。')
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--training-batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    runs = work_dir / "runs" / f"batch-{args.training_batch_size}"
    manifest_file = work_dir / MANIFEST
    saved_hash = runs / "subset.sha256"
    if not saved_hash.is_file() or not manifest_file.is_file():
        raise SystemExit("Run scripts/run_repro.sh first.")
    if saved_hash.read_text().strip() != hashlib.sha256(manifest_file.read_bytes()).hexdigest():
        raise SystemExit("The dataset manifest differs from the one used for training.")
    manifest = check(work_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    dataset = DG360Dataset(
        work_dir / "subset" / "dataset" / "val", 16, 1, 8, (224, 1120), device
    )
    if len(dataset) != manifest["splits"]["val"]["selected_clips"]:
        raise ValueError("The prepared validation clip count differs from the manifest.")
    a = load_model(runs / "repro_A" / "model_ep_4.pt", ["sal"], device)
    b = load_model(runs / "repro_B" / "model_ep_4.pt", ["sal", "ss"], device)
    rows, examples, worst = evaluate(dataset, a, b, device)
    out = runs / "comparison"
    write_report(out, manifest, dataset, rows, examples, worst, args.training_batch_size)
    print(f"Results: {out / 'summary.md'}")


if __name__ == "__main__":
    main()

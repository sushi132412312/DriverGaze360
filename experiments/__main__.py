"""Run the extended DriverGaze360 experiments from the repository root."""

from __future__ import annotations

import argparse
from pathlib import Path

from .protocol import CORE, REFERENCE, RUNS


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("worker count cannot be negative")
    return n


def quality(value):
    q = int(value)
    if not 1 <= q <= 100:
        raise argparse.ArgumentTypeError("JPEG quality must be in the range 1 to 100")
    return q


def parser():
    cli = argparse.ArgumentParser(prog="python -m experiments", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check the published split and score tables offline (stdlib only)")
    smoke = commands.add_parser(
        "smoke", help="One small training and validation pass per core model, offline"
    )
    smoke.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, label in (
        ("prepare", "Build train29, main5 and extra6 compact caches"),
        ("check", "Check cache metadata, labels and all frame filenames"),
        ("train", "Train one named model for five epochs"),
        ("average", "Score the last three and all five parameter checkpoints"),
        ("prior", "Fit vehicle-state priors from train29 metadata"),
        ("export-ab", "Convert original A/B training runs into six inference checkpoints"),
        ("baselines", "Evaluate A/B, weight averages and vehicle-state controls"),
        ("benchmark", "Benchmark original and shared B decoders (CUDA)"),
        ("report", "Recompute slide metrics and write differences from the archive"),
        ("reproduce", "Prepare, train three models, average PG checkpoints and report"),
    ):
        sub = commands.add_parser(name, help=label, description=label)
        sub.add_argument(
            "work", type=Path, help="Extended experiment workspace, separate from the repository"
        )
        if name in ("reproduce", "prepare"):
            sub.add_argument("--raw-root", type=Path, help="Existing dataset root containing train/ and val/")
            sub.add_argument(
                "--download", action="store_true", help="Fetch missing media at the pinned HF revision"
            )
            sub.add_argument(
                "--train-quality", type=quality, default=96, help="Training JPEG quality (default 96)"
            )
            sub.add_argument(
                "--val-quality", type=quality, default=98, help="Validation JPEG quality (default 98)"
            )
        if name in ("reproduce", "prepare", "train", "average", "baselines"):
            sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if name in ("reproduce", "train", "average", "baselines"):
            sub.add_argument(
                "--workers", type=nonnegative, default=6, help="Data loader workers (default 6, 0 allowed)"
            )
        if name in ("train", "average"):
            sub.add_argument("--run", choices=RUNS, required=True)
        if name in ("reproduce", "train"):
            sub.add_argument("--resume", action="store_true", help="Continue the most recent complete epoch")
        if name in ("reproduce", "baselines", "export-ab"):
            sub.add_argument(
                "--ab-runs",
                type=Path,
                required=name == "export-ab",
                help="A/B runs/batch-2 directory with subset.sha256 and repro_A, repro_B",
            )
        if name == "prior":
            sub.add_argument("--csv-root", type=Path, help="Root containing train/.../sim_gaze_df.csv")
        if name == "benchmark":
            sub.add_argument(
                "--weights", type=Path, help="B epoch-5 checkpoint (defaults to WORK/weights/B_ep4.pt)"
            )
        if name == "report":
            sub.add_argument("--new-only", action="store_true", help="Score ObjSeg/PG rows only")
            sub.add_argument(
                "--exact", action="store_true", help="Fail on a difference at published precision"
            )
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    cmd = args.command
    if cmd == "verify":
        from .report import verify

        verify()
        return
    if cmd == "smoke":
        from .smoke import smoke

        smoke(get_device(args.device))
        return

    work = args.work.expanduser().resolve()
    if work == REFERENCE.resolve() or REFERENCE.resolve() in work.parents:
        raise SystemExit("Choose a separate work directory, outside the published results.")
    if cmd == "check":
        from .prepare import check_cache

        check_cache(work)
        return
    if cmd == "report":
        from .report import report

        report(work / "results", work / "report", args.new_only, args.exact)
        return
    if cmd == "prior":
        from .priors import fit

        fit(args.csv_root or work / "compact", work / "priors")
        return
    if cmd == "export-ab":
        from .averaging import export_ab

        export_ab(args.ab_runs, work / "weights")
        return
    if cmd == "benchmark":
        from .gpu_shared_benchmark import benchmark

        benchmark(args.weights or work / "weights/B_ep4.pt", work / "results/gpu_shared_benchmark.json")
        return

    from .prepare import check_cache, prepare

    if cmd in ("reproduce", "baselines") and args.ab_runs is not None:
        from .averaging import check_ab_runs

        check_ab_runs(args.ab_runs)
    device = get_device(args.device)
    if cmd in ("prepare", "reproduce"):
        raw = args.raw_root or work / "subset/dataset"
        prepare(work, raw, args.download, device, args.train_quality, args.val_quality)
        if cmd == "prepare":
            return

    cache = check_cache(work)
    if cmd in ("train", "reproduce", "average"):
        from .averaging import evaluate_averages
        from .fast_train_pg import train

        for run in CORE if cmd == "reproduce" else (args.run,):
            if cmd != "average":
                train(work, run, device, args.workers, cache, args.resume)
            if cmd == "average" or (cmd == "reproduce" and run in ("pg", "pg_w0")):
                evaluate_averages(work, run, device, args.workers, cache_info=cache)
    if cmd == "baselines" or (cmd == "reproduce" and args.ab_runs is not None):
        from .compact_val_eval import baselines

        baselines(work, args.ab_runs, device, args.workers)
    if cmd == "reproduce":
        from .report import report

        report(work / "results", work / "report", new_only=args.ab_runs is None)


def get_device(name):
    import torch

    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. Install a CUDA-enabled PyTorch build or use --device cpu for testing."
        )
    return torch.device(name)


if __name__ == "__main__":
    main()

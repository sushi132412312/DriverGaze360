"""Plan and download the fixed DriverGaze360 subset used in the reproduction."""

import argparse
import csv
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile


REPO = "dfki-av/drivergaze360"
SPLITS = ("train", "val")
FRACTION = 0.10
SEED = 123
METADATA = "sim_gaze_df.csv"
MEDIA = ("rgb.mp4", "saliency.mp4", "dt.mp4", "is.tar")
MANIFEST = "subset_manifest.json"


def clip_count(frames):
    # Match DG360Dataset.make_samples for T=16, stride=1 and an 8-frame step.
    return len(range(30, frames - 16, 8))


def select_recordings(recordings, split):
    shuffled = sorted((row for row in recordings if row["clips"]), key=lambda row: row["path"])
    if not shuffled:
        raise ValueError(f"No usable recordings in {split}")
    random.Random(f"{SEED}:{split}").shuffle(shuffled)
    target = FRACTION * sum(row["clips"] for row in shuffled)
    running = 0
    best_end = 1
    best_error = float("inf")
    for end, row in enumerate(shuffled, start=1):
        running += row["clips"]
        error = abs(running - target)
        if error < best_error:
            best_end, best_error = end, error
    return sorted(shuffled[:best_end], key=lambda row: row["path"])


def write_manifest(path, manifest):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def show_summary(manifest):
    print(f'Dataset revision: {manifest["revision"]}')
    for split, data in manifest["splits"].items():
        selected = data["recordings"]
        fraction = data["selected_clips"] / data["total_clips"]
        size = sum(row["packed_bytes"] for row in selected) / 1e9
        print(
            f'{split}: {len(selected)}/{data["total_recordings"]} recordings, '
            f'{data["selected_clips"]}/{data["total_clips"]} clips ({fraction:.2%}), '
            f'{size:.2f} GB packed'
        )


def plan(work_dir, workers):
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm import tqdm

    manifest_path = work_dir / MANIFEST
    if manifest_path.exists():
        show_summary(json.loads(manifest_path.read_text(encoding="utf-8")))
        print(f"Reusing {manifest_path}")
        return

    work_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    revision = api.dataset_info(REPO, token=True).sha
    manifest = {"repo": REPO, "revision": revision, "seed": SEED, "fraction": FRACTION, "splits": {}}

    def read_recording(entry):
        recording, files = entry
        missing = set((*MEDIA, METADATA)) - files.keys()
        if missing:
            raise ValueError(f"{recording} is missing {sorted(missing)}")
        path = hf_hub_download(
            REPO,
            f"{recording}/{METADATA}",
            repo_type="dataset",
            revision=revision,
            local_dir=work_dir / "catalog",
            token=True,
        )
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            if "Frame" not in (rows.fieldnames or []):
                raise ValueError(f"Expected a Frame column in {recording}/{METADATA}")
            frames = sum(1 for _ in rows)
        return {
            "path": recording,
            "frames": frames,
            "clips": clip_count(frames),
            "packed_bytes": sum(files[name] for name in (*MEDIA, METADATA)),
        }

    for split in SPLITS:
        files_by_recording = {}
        split_path = f"dataset/{split}"
        for item in api.list_repo_tree(
            REPO, path_in_repo=split_path, recursive=True, repo_type="dataset",
            revision=revision, token=True,
        ):
            parts = item.path.split("/")
            if len(parts) == 6 and parts[-1] in (*MEDIA, METADATA):
                files_by_recording.setdefault("/".join(parts[:-1]), {})[parts[-1]] = item.size
        with ThreadPoolExecutor(max_workers=workers) as pool:
            catalog = list(tqdm(
                pool.map(read_recording, sorted(files_by_recording.items())),
                total=len(files_by_recording), desc=f"{split} CSVs",
            ))
        selected = select_recordings(catalog, split)
        manifest["splits"][split] = {
            "total_recordings": len(catalog),
            "total_clips": sum(row["clips"] for row in catalog),
            "selected_clips": sum(row["clips"] for row in selected),
            "recordings": selected,
        }
    write_manifest(manifest_path, manifest)
    show_summary(manifest)
    print(f"Saved {manifest_path}")


def fetch(work_dir, workers, jobs):
    from huggingface_hub import snapshot_download
    if __package__:
        from .align_repro_frames import align
    else:
        from align_repro_frames import align

    manifest_path = work_dir / MANIFEST
    if not manifest_path.is_file():
        raise SystemExit("Run the plan command before fetch.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = [
        f'{recording["path"]}/{name}'
        for split in manifest["splits"].values()
        for recording in split["recordings"]
        for name in (*MEDIA, METADATA)
    ]
    subset = work_dir / "subset"
    show_summary(manifest)
    snapshot_download(
        manifest["repo"], repo_type="dataset", revision=manifest["revision"],
        local_dir=subset, allow_patterns=paths, max_workers=workers, token=True,
    )
    missing = [path for path in paths if not (subset / path).is_file()]
    if missing:
        raise FileNotFoundError(f"Download incomplete, for example: {missing[0]}")
    script = Path(__file__).with_name("prepare_dataset.sh")
    subprocess.run(["bash", str(script), str(subset / "dataset"), str(jobs)], check=True)
    for split in manifest["splits"].values():
        for recording in split["recordings"]:
            align(work_dir, recording)
    check(work_dir)


def check(work_dir):
    manifest_path = work_dir / MANIFEST
    if not manifest_path.is_file():
        raise SystemExit("Run the plan command before preparing the dataset.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subset = work_dir / "subset"
    modalities = (("rgb", "jpg"), ("saliency", "jpg"), ("DT", "jpg"), ("IS", "png"))
    for split in SPLITS:
        expected = {row["path"]: row["frames"] for row in manifest["splits"][split]["recordings"]}
        actual = {
            path.relative_to(subset).as_posix()
            for path in (subset / "dataset" / split).glob("*/*/*")
            if path.is_dir()
        }
        if set(expected) != actual:
            missing = sorted(set(expected) - actual)
            extra = sorted(actual - set(expected))
            raise ValueError(f"{split} differs from manifest: missing={missing[:3]}, extra={extra[:3]}")
        for path, frames in expected.items():
            home = subset / path
            if not (home / METADATA).is_file():
                raise FileNotFoundError(home / METADATA)
            for directory, extension in modalities:
                frame_dir = home / directory
                filenames = sorted(item.name for item in frame_dir.iterdir() if item.is_file())
                if len(filenames) != frames or any(
                    name != f"{index:06d}.{extension}"
                    for index, name in enumerate(filenames, start=1)
                ):
                    raise ValueError(f"Incomplete frames at {frame_dir}; expected 1 to {frames}.")
    show_summary(manifest)
    print(f"Prepared dataset at {subset / 'dataset'}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "fetch", "check"))
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4, help="Parallel Hugging Face downloads")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel FFmpeg/tar recordings")
    args = parser.parse_args()
    if args.workers < 1 or args.jobs < 1:
        parser.error("--workers and --jobs must be positive")
    work_dir = args.work_dir.resolve()
    if args.action == "plan":
        plan(work_dir, args.workers)
    elif args.action == "fetch":
        fetch(work_dir, args.workers, args.jobs)
    else:
        check(work_dir)


if __name__ == "__main__":
    main()

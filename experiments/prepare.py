"""Build compact frames from the pinned dataset or an existing local subset."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import HUB_REPO, REVISION, ROOT, SIZE, Recording, digest, save_json, splits

MASK = ROOT / "dataset/self_mask.png"
CSV = "sim_gaze_df.csv"


def check_metadata(path: Path, rec: Recording) -> None:
    with path.open(encoding="utf-8-sig", newline="") as f:
        count = 0
        for count, row in enumerate(csv.DictReader(f), 1):
            if float(row["Frame"]) != count:
                raise ValueError(f"Nonconsecutive frame in {path}, row {count}")
            if not all(math.isfinite(float(row[k])) for k in ("gaze_x", "gaze_y", "steer", "vel_x", "vel_y")):
                raise ValueError(f"Non-finite label or vehicle state in {path}, row {count}")
    if count != rec.frames:
        raise ValueError(f"{path} has {count} rows, expected {rec.frames}")


def frame_ids(rec: Recording):
    # Every window overlaps the next by eight frames.
    return range(rec.starts[0] + 1, rec.starts[-1] + 17), range(46, rec.starts[-1] + 17, 8)


def index_files(folder: Path, indices: range, ext: str) -> None:
    files = {f.name for f in folder.iterdir() if f.is_file() and f.stat().st_size > 0}
    expected = {f"{i:06d}.{ext}" for i in indices}
    if files != expected:
        sample = sorted(files ^ expected)[:3]
        raise ValueError(f"Missing, empty or unexpected frames in {folder}: {sample}")


def check_one(folder: Path, rec: Recording, quality=None, size=SIZE):
    info = json.loads((folder / "cache.json").read_text(encoding="utf-8"))
    expected = {
        "format": 1,
        "revision": REVISION,
        "split": rec.split,
        "recording": rec.name,
        "frames": rec.frames,
        "clips": rec.clips,
        "size": list(size),
        "csv_sha256": digest(folder / CSV),
        "self_mask_sha256": digest(MASK) if rec.partition == "train" else None,
    }
    if any(info.get(k) != v for k, v in expected.items()) or not 1 <= info["quality"] <= 100:
        raise ValueError(f"Stale or incompatible cache at {folder}. Use a new workspace.")
    if quality is not None and info["quality"] != quality:
        raise ValueError(f"JPEG quality differs at {folder}. Use a new workspace.")
    check_metadata(folder / CSV, rec)
    rgb, labels = frame_ids(rec)
    index_files(folder / "rgb_224", rgb, "jpg")
    index_files(folder / "sal_224", labels, "png")
    if rec.partition == "train":
        for name in ("ss_all_224", "ss_att_224"):
            index_files(folder / name, labels, "png")
    return info


def check_cache(work: Path, recordings=None):
    recordings = recordings or splits()
    config = {}
    for name, records in recordings.items():
        rows = [check_one(work / "compact" / r.relative, r) for r in records]
        config[name] = rows
        print(
            f"{name}: {len(rows)} recordings, {sum(r.clips for r in records)} clips,"
            f" JPEG quality {sorted({x['quality'] for x in rows})}"
        )
    return config


def get_source(root: Path, rec: Recording, name: str, scratch: Path, download: bool) -> Path:
    source = root / rec.relative / name
    if source.is_file():
        return source
    if not download:
        raise FileNotFoundError(f"{source} not found. Set --raw-root or pass --download after hf auth login.")
    from huggingface_hub import hf_hub_download

    path = (Path("dataset") / rec.relative / name).as_posix()
    return Path(
        hf_hub_download(
            repo_id=HUB_REPO,
            repo_type="dataset",
            revision=REVISION,
            filename=path,
            local_dir=scratch / "download",
            token=True,
        )
    )


def frames_from_video(root, rec, kind, scratch, download):
    extracted = root / rec.relative / kind
    if extracted.is_dir() and (extracted / "000001.jpg").is_file():
        return extracted
    path = get_source(root, rec, f"{kind}.mp4", scratch, download)
    target = scratch / kind
    target.mkdir()
    # Extra video frames past the annotation table stay in the temporary directory.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "4",
            "-i",
            str(path),
            "-q:v",
            "1",
            "-qmin",
            "1",
            "-start_number",
            "1",
            str(target / "%06d.jpg"),
        ],
        check=True,
    )
    if not (target / f"{rec.frames:06d}.jpg").exists():
        raise ValueError(f"Decoded video shorter than its annotations: {rec.name}/{kind}")
    return target


def instances(root, rec, scratch, download, targets):
    folder = root / rec.relative / "IS"
    if folder.is_dir() and (folder / f"{targets[0]:06d}.png").exists():
        return folder
    archive = get_source(root, rec, "is.tar", scratch, download)
    dest = scratch / "IS"
    dest.mkdir()
    required = {f"{i:06d}.png" for i in targets}
    with tarfile.open(archive, "r:*") as tar:
        for entry in tar:
            name = Path(entry.name).name
            if not entry.isfile() or name not in required:
                continue
            # Only regular files with an explicitly expected numeric basename are written.
            with tar.extractfile(entry) as src, (dest / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            required.remove(name)
    if required:
        raise ValueError(f"{archive}: missing masks {sorted(required)[:3]}")
    return dest


def build_cache(
    folder, rec, csv_source, rgb_source, sal_source, instance_source, device, quality, size=SIZE, chunk=16
):
    """Resize frames and produce the two supervision targets using the archived equations."""
    import cv2
    import torch
    import torchvision
    from torchvision.io import decode_jpeg, decode_png, read_file
    from torchvision.transforms import v2

    from utils.data import get_bin_masks, get_instance_masks, get_seen_objects

    check_metadata(csv_source, rec)
    has_masks = rec.partition == "train"
    if has_masks and instance_source is None:
        raise ValueError(f"Missing instance labels for {rec.name}")
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(csv_source, folder / CSV)
    dirs = ["rgb_224", "sal_224"]
    if has_masks:
        dirs.extend(["ss_att_224", "ss_all_224"])
    for name in dirs:
        (folder / name).mkdir()
    resize = v2.Resize(size=size)
    discrete = v2.Resize(size=size, interpolation=v2.InterpolationMode.NEAREST_EXACT)
    rgb_ids, targets = frame_ids(rec)

    def write(img, name, i):
        if name == "rgb_224":
            path = folder / name / f"{i:06d}.jpg"
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            opts = [cv2.IMWRITE_JPEG_QUALITY, quality]
        else:
            path = folder / name / f"{i:06d}.png"
            opts = [cv2.IMWRITE_PNG_COMPRESSION, 1]
        # tofile supports non-ASCII Windows workspaces.
        ok, data = cv2.imencode(path.suffix, img, opts)
        if not ok:
            raise OSError(f"Image encoding failed: {path}")
        data.tofile(path)

    for pos in range(0, len(rgb_ids), chunk):
        indices = rgb_ids[pos : pos + chunk]
        raw = [read_file(str(rgb_source / f"{i:06d}.jpg")) for i in indices]
        frames = decode_jpeg(raw, mode="RGB", device=device)
        resized = resize(torch.stack(frames)).permute(0, 2, 3, 1).cpu().numpy()
        for i, arr in zip(indices, resized, strict=True):
            write(arr, "rgb_224", i)
        del frames, resized
    if has_masks:
        self_mask = discrete(decode_png(read_file(str(MASK)), mode="GRAY").to(device)) / 255.0
    for i in targets:
        sal = decode_jpeg(read_file(str(sal_source / f"{i:06d}.jpg")), mode="GRAY", device=device)
        sal = resize(sal)
        write(sal.squeeze(0).cpu().numpy(), "sal_224", i)
        if has_masks:
            ins = decode_png(read_file(str(instance_source / f"{i:06d}.png")), mode="RGB").to(device)
            ins = discrete(ins)
            mask = (get_bin_masks(is_img=ins) - self_mask).clamp(0, 255)
            attended = get_seen_objects(ins, mask, saliency=sal.float() / 255.0)
            all_objects = mask.repeat(3, 1, 1).to(torch.uint8) * ins
            for kind, objects in (("att", attended), ("all", all_objects)):
                labels = get_instance_masks(objects).to(torch.uint8).cpu().numpy()
                write(labels, f"ss_{kind}_224", i)
    save_json(
        folder / "cache.json",
        {
            "format": 1,
            "revision": REVISION,
            "split": rec.split,
            "recording": rec.name,
            "frames": rec.frames,
            "clips": rec.clips,
            "size": list(size),
            "csv_sha256": digest(folder / CSV),
            "quality": quality,
            "self_mask_sha256": digest(MASK) if has_masks else None,
            "device": str(device),
            "torchvision": torchvision.__version__,
            "opencv": cv2.__version__,
        },
    )
    return check_one(folder, rec, quality, size)


def prepare(work, root, download, device, train_quality=96, val_quality=98):
    work.mkdir(parents=True, exist_ok=True)
    for records in splits().values():
        for rec in records:
            quality = train_quality if rec.partition == "train" else val_quality
            target = work / "compact" / rec.relative
            if target.exists():
                check_one(target, rec, quality)
                print(f"Reusing {rec.relative}")
                continue
            print(f"Preparing {rec.relative} at JPEG Q{quality}", flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="prep-", dir=work) as tmp:
                scratch = Path(tmp)
                source = get_source(root, rec, CSV, scratch, download)
                check_metadata(source, rec)
                rgb = frames_from_video(root, rec, "rgb", scratch, download)
                sal = frames_from_video(root, rec, "saliency", scratch, download)
                labels = None
                if rec.partition == "train":
                    labels = instances(root, rec, scratch, download, frame_ids(rec)[1])
                build_cache(scratch / "ready", rec, source, rgb, sal, labels, device, quality)
                (scratch / "ready").rename(target)

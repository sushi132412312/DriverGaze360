"""Optional single-process cache of resized RGB bytes for repeated epochs."""
import os
import shutil
from pathlib import Path

import torch
from torchvision.io import decode_jpeg, read_file


def load_resized_rgb(dataset, data_idx, indices):
    # Only used by the single-GPU, num_workers=0 reproduction script.
    # Keys include the source recording and frame. Keep the original JPEGs.
    h, w = dataset.img_size
    src = Path(dataset.data_paths[data_idx]) / 'rgb'
    folder = src.parent / f'.dg360-rgb-{h}x{w}-v1'
    folder.mkdir(exist_ok=True)
    paths = [folder / f'{i + 1:06}.bin' for i in indices]
    frames = [src / f'{i + 1:06}.jpg' for i in indices]
    numel = 3 * h * w
    def valid(path, frame):
        try:
            info = path.stat()
            return info.st_size == numel and info.st_mtime_ns >= frame.stat().st_mtime_ns
        except FileNotFoundError:
            return False

    present = [valid(p, f) for p, f in zip(paths, frames)]
    if all(present):
        cpu = torch.stack([torch.from_file(str(p), size=numel, dtype=torch.uint8) for p in paths])
        x = cpu.view(len(paths), 3, h, w).to(dataset.device)
    else:
        decoded = decode_jpeg([read_file(str(f)) for f in frames], mode='RGB', device=dataset.device)
        x = dataset.rgb_transforms.transforms[0](torch.stack(decoded).to(dataset.device))
        # Allow for checkpoints, reports and space for the underlying system.
        if shutil.disk_usage(folder).free > 24 * 1024 ** 3:
            cpu = x.contiguous().cpu().numpy()
            for i, path in enumerate(paths):
                if not present[i]:
                    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
                    tmp.write_bytes(cpu[i].tobytes())
                    tmp.replace(path)
    for transform in dataset.rgb_transforms.transforms[1:]:
        x = transform(x)
    return x

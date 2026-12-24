"""Offline checks for the extended experiments. Run with unittest discover."""

import io
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from experiments.averaging import average_into, load_epochs
from experiments.compact import CompactDG360Dataset
from experiments.prepare import (
    CSV,
    build_cache,
    check_one,
    frame_ids,
    frames_from_video,
    get_source,
    instances,
)
from experiments.priors import state_group, target_pixels
from experiments.protocol import HUB_REPO, REFERENCE, REVISION, RUNS, Recording, splits
from experiments.report import aggregate, read_csv, reference, verify
from experiments.smoke import SMALL, make_sample
from models.drivergaze360_pg import GatedObjectGuidance, PanoConv3d


class ProtocolTests(unittest.TestCase):
    def test_splits_and_frame_numbers(self):
        sets = splits()
        self.assertEqual([sum(r.clips for r in v) for v in sets.values()], [6066, 6138, 2508])
        for recs in sets.values():
            for rec in recs:
                rgb, labels = frame_ids(rec)
                self.assertEqual(list(labels), [s + 16 for s in rec.starts])
                self.assertEqual((rgb[0], rgb[-1]), (31, labels[-1]))
        self.assertEqual([RUNS[k].w_nss for k in ("pg", "pg_w0")], [0.05, 0.0])
        self.assertEqual(RUNS["objseg"].mask, "all")

    def test_missing_and_duplicate_rows(self):
        rows = read_csv(REFERENCE / "per_recording.csv")
        self.assertEqual(aggregate(rows)[0], reference())
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]])
        verify()

    def test_state_and_gaze_boundaries(self):
        # Prediction uses 16 vehicle-state frames. Only the label may use later gaze.
        state = np.zeros((16, 3))
        state[:, 1] = 10
        self.assertEqual(state_group(state)[0], 12)
        gaze = np.full((33, 2), 100.0)
        gaze[31, 0] += 100
        gaze[32, 0] += 200
        self.assertEqual(len(target_pixels(gaze, 0)), 2)

    def test_pinned_download(self):
        r = splits()["extra6"][0]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError):
                get_source(root, r, CSV, root, False)
            with patch("huggingface_hub.hf_hub_download", return_value=str(root / CSV)) as fetch:
                get_source(root, r, CSV, root, True)
                kwargs = fetch.call_args.kwargs
                self.assertEqual(kwargs["repo_id"], HUB_REPO)
                self.assertEqual(kwargs["revision"], REVISION)
                self.assertEqual(kwargs["filename"], f"dataset/val/{r.name}/{CSV}")


class NumericalTests(unittest.TestCase):
    def test_gating_and_circular_padding(self):
        sal = torch.randn(1, 32, 4, 8)
        seg = torch.randn_like(sal)
        gate = GatedObjectGuidance()
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 3136)
        self.assertTrue(torch.equal(gate(sal, seg)[0], sal))
        conv = PanoConv3d(1, 1, kernel_size=(1, 1, 3), padding=(0, 0, 1))
        with torch.no_grad():
            conv.conv.weight.fill_(1)
        x = torch.zeros(1, 1, 1, 1, 5)
        x[..., -1] = 7
        self.assertEqual(conv(x)[..., 0].item(), 7)

    def test_buffer_policy_and_missing_epoch(self):
        model = torch.nn.BatchNorm1d(2)
        states = []
        for v in (2, 4, 6):
            states.append({k: torch.full_like(t, v) for k, t in model.state_dict().items()})
        average_into(model, states)
        self.assertEqual(model.weight[0].item(), 4)
        self.assertEqual(model.running_mean[0].item(), 2)
        self.assertEqual(model.num_batches_tracked.item(), 2)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_epochs(Path(td), [0, 1, 2])


class CacheTests(unittest.TestCase):
    def test_masks_and_cache_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            records, _ = make_sample(work, torch.device("cpu"))
            r = records["train29"][0]
            folder = work / "compact" / r.relative
            check_one(folder, r, quality=96, size=SMALL)
            with self.assertRaises(ValueError):
                check_one(folder, r, quality=98, size=SMALL)
            (folder / "ss_att_224/000046.png").unlink()
            with self.assertRaises(ValueError):
                check_one(folder, r, quality=96, size=SMALL)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for packed media")
    def test_video_and_tar(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rec = Recording("C999/001/001", 47, 1, "train29")
            src = root / rec.relative
            src.mkdir(parents=True)
            (src / CSV).write_text(
                "Frame,gaze_x,gaze_y,steer,vel_x,vel_y\n"
                + "".join(f"{i},1500,250,0,10,0\n" for i in range(1, 48)),
                encoding="utf8",
            )
            for name in ("rgb", "saliency"):
                video = cv2.VideoWriter(
                    str(src / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (SMALL[1], SMALL[0])
                )
                self.assertTrue(video.isOpened())
                for _ in range(49):  # two unannotated trailing frames
                    video.write(np.full((*SMALL, 3), 180, np.uint8))
                video.release()
            content = cv2.imencode(".png", np.full((*SMALL, 3), 14, np.uint8))[1].tobytes()
            with tarfile.open(src / "is.tar", "w") as tar:
                info = tarfile.TarInfo("nested/000046.png")
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
            args = root, rec
            rgb = frames_from_video(*args, "rgb", root, False)
            sal = frames_from_video(*args, "saliency", root, False)
            masks = instances(*args, root, False, frame_ids(rec)[1])
            build_cache(
                root / "cache" / rec.relative,
                rec,
                src / CSV,
                rgb,
                sal,
                masks,
                torch.device("cpu"),
                96,
                size=SMALL,
            )
            ds = CompactDG360Dataset(root / "cache/train", [rec.name], "all", SMALL)
            self.assertEqual(ds[0]["frame"], 46)
            self.assertEqual(ds[0]["ss"].max().item(), 5)


if __name__ == "__main__":
    unittest.main()

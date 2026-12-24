"""End-to-end RTX 5090 GPU benchmark for DriverGaze360 original vs shared decoder.

Tests:
1. Exact / AMP numerical equivalence of full network (VideoSwin3D-S + Dual-Head Decoder).
2. Decoder-only GPU latency (original vs shared, AMP FP16 & FP32).
3. Full-network dual-head inference latency & peak VRAM (bs=1, 2, 4).
4. Full-network training step (forward + Criterion + backward + AdamW) latency & peak VRAM
   at bs=2 and bs=4, directly testing whether shared decoder resolves bs=4 OOM on 32GB GPU.
"""

import gc
import json
import time
from pathlib import Path
from statistics import median, quantiles

import torch

from losses import Criterion
from models.drivergaze360_net import DriverGaze360


def forward_shared(model: DriverGaze360, x: torch.Tensor) -> dict[str, torch.Tensor]:
    x_perm = x.permute(0, 2, 1, 3, 4)
    b_out = model.backbone(x_perm)
    d = model.decoder
    y0, y1, y2, y3 = b_out
    z = torch.cat((d.convtsp1(y0), y1), dim=2)
    z = torch.cat((d.convtsp2(z), y2), dim=2)
    z = torch.cat((d.convtsp3(z), y3), dim=2)
    out = {"sal": d.sal_head(z).squeeze(2)}
    if "ss" in d.heads:
        out["ss"] = d.ss_head(z).squeeze(2)
    return out


def forward_original(model: DriverGaze360, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return model(x)


def decoder_original(decoder, b_out):
    return {head: decoder(b_out, head=head) for head in decoder.heads}


def decoder_shared(decoder, b_out):
    y0, y1, y2, y3 = b_out
    z = torch.cat((decoder.convtsp1(y0), y1), dim=2)
    z = torch.cat((decoder.convtsp2(z), y2), dim=2)
    z = torch.cat((decoder.convtsp3(z), y3), dim=2)
    return {
        "sal": decoder.sal_head(z).squeeze(2),
        "ss": decoder.ss_head(z).squeeze(2),
    }


def bench_inference(
    model, bs: int, use_amp: bool, warmups: int = 6, pairs: int = 20, decoder_only: bool = False
):
    device = torch.device("cuda")
    torch.manual_seed(123)
    x = torch.randn(bs, 16, 3, 224, 1120, device=device, dtype=torch.float32)

    if decoder_only:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            b_out = model.backbone(x.permute(0, 2, 1, 3, 4))

        def fn_orig():
            return decoder_original(model.decoder, b_out)

        def fn_sh():
            return decoder_shared(model.decoder, b_out)
    else:

        def fn_orig():
            return forward_original(model, x)

        def fn_sh():
            return forward_shared(model, x)

    # Numerical check
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out_o = fn_orig()
        out_s = fn_sh()
    max_err = {k: float((out_o[k].float() - out_s[k].float()).abs().max().item()) for k in out_o}
    mean_err = {k: float((out_o[k].float() - out_s[k].float()).abs().mean().item()) for k in out_o}
    del out_o, out_s
    torch.cuda.synchronize()

    # Peak memory check
    peaks = {}
    for name, fn in (("original", fn_orig), ("shared", fn_sh)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            output = fn()
        torch.cuda.synchronize()
        del output
        peaks[name] = round(torch.cuda.max_memory_allocated() / 1024**3, 4)

    # Alternating paired timing
    times = {"original": [], "shared": []}
    fns = (("original", fn_orig), ("shared", fn_sh))
    with torch.inference_mode():
        for i in range(-warmups, pairs):
            order = fns if i % 2 == 0 else fns[::-1]
            for name, fn in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _ = fn()
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - t0) / 1e6
                if i >= 0:
                    times[name].append(ms)

    med_o, med_s = median(times["original"]), median(times["shared"])
    return {
        "batch_size": bs,
        "amp": use_amp,
        "scope": "decoder_only" if decoder_only else "full_net",
        "max_abs_err": max_err,
        "mean_abs_err": mean_err,
        "peak_vram_gib": peaks,
        "vram_saved_gib": round(peaks["original"] - peaks["shared"], 4),
        "original_q1_med_q3_ms": [round(v, 3) for v in quantiles(times["original"], n=4, method="inclusive")],
        "shared_q1_med_q3_ms": [round(v, 3) for v in quantiles(times["shared"], n=4, method="inclusive")],
        "median_reduction_pct": round(100.0 * (1.0 - med_s / med_o), 2),
        "faster_pairs": sum(s < o for o, s in zip(times["original"], times["shared"], strict=True)),
        "pairs": pairs,
    }


def bench_train_step(weights_path: Path, bs: int, mode: str, steps: int = 5, warmups: int = 2):
    """Test real training step (forward + Criterion + backward + AdamW) and record OOM or peak VRAM/latency."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    try:
        model = DriverGaze360(heads=["sal", "ss"], pretrained=False).to(device).train()
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(sd, strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(enabled=True)
        crit = Criterion(w_sal=1, w_ss=1, w_nss=0, w_cc=1, w_kld=1, w_mse=0).to(device)

        torch.manual_seed(123)
        rgb = torch.randn(bs, 16, 3, 224, 1120, device=device)
        gt_sal = torch.rand(bs, 1, 224, 1120, device=device)
        gt_ss = torch.randint(0, 7, (bs, 224, 1120), device=device)
        fix = (torch.rand(bs, 1, 224, 1120, device=device) > 0.995).float()
        weights = torch.ones(bs, device=device)

        step_ms = []
        for i in range(-warmups, steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                preds = forward_shared(model, rgb) if mode == "shared" else forward_original(model, rgb)
            preds_f = {k: v.float() for k, v in preds.items()}
            losses = crit(gts={"sal": gt_sal, "ss": gt_ss}, preds=preds_f, fixation=fix, weights=weights)
            loss = bs * losses["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - t0) / 1e6
            if i >= 0:
                step_ms.append(ms)

        peak = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
        reserved = round(torch.cuda.max_memory_reserved() / 1024**3, 4)
        res = {
            "batch_size": bs,
            "mode": mode,
            "status": "OK",
            "peak_allocated_gib": peak,
            "peak_reserved_gib": reserved,
            "median_step_ms": round(median(step_ms), 2),
            "step_ms": [round(x, 2) for x in step_ms],
        }
    except torch.cuda.OutOfMemoryError as e:
        res = {
            "batch_size": bs,
            "mode": mode,
            "status": "OOM",
            "error": str(e)[:200],
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
        }
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return res


def benchmark(weights_path: Path, out_path: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU timing requires a CUDA device.")
    out_path.parent.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda")
    model = DriverGaze360(heads=["sal", "ss"], pretrained=False).to(device).eval()
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(sd, strict=True)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "weights": str(weights_path.name),
        "inference": [],
        "training_step": [],
    }

    for bs in (1, 2, 4):
        for amp in (True, False):
            if bs == 4 and not amp:
                continue
            r = bench_inference(model, bs=bs, use_amp=amp, warmups=6, pairs=20, decoder_only=False)
            report["inference"].append(r)
            print(
                f"[INF full  bs={bs} amp={amp}] {r['original_q1_med_q3_ms'][1]:.2f} -> {r['shared_q1_med_q3_ms'][1]:.2f} ms ({r['median_reduction_pct']:+.2f}%) max_err={r['max_abs_err']}",
                flush=True,
            )

    for bs in (1, 2):
        r = bench_inference(model, bs=bs, use_amp=True, warmups=6, pairs=20, decoder_only=True)
        report["inference"].append(r)
        print(
            f"[INF dec   bs={bs} amp=True] {r['original_q1_med_q3_ms'][1]:.2f} -> {r['shared_q1_med_q3_ms'][1]:.2f} ms ({r['median_reduction_pct']:+.2f}%) max_err={r['max_abs_err']}",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    for bs in (2, 4):
        for mode in ("original", "shared"):
            r = bench_train_step(weights_path, bs=bs, mode=mode)
            report["training_step"].append(r)
            print(
                f"[TRAIN bs={bs} {mode:8s}] status={r['status']} peak={r.get('peak_allocated_gib')} GiB step={r.get('median_step_ms')} ms",
                flush=True,
            )

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GPU benchmark to {out_path}", flush=True)

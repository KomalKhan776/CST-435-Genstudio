"""Sampling-speed benchmark: VAE vs DDPM at several step counts.

    python -m training.benchmark_speed --device cpu  --steps 10,50,100,250 --batch 8 --trials 3
    python -m training.benchmark_speed --device cuda --steps 50,250,1000

What is timed: the generation call itself (latent sampling / denoising loop,
including copying the result to CPU). PNG encoding is timed separately.
What is not timed: model loading, signing, database writes, HTTP, and the browser.
So these numbers are a lower bound on what a user of the hosted app waits.
One untimed warm-up run precedes the timed trials. Compare models only on the
same device and batch size.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import torch

from genstudio.imaging import png_bytes
from genstudio.registry import load_models


def timed(fn, trials: int):
    fn()  # warm-up, not timed
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    out = []
    for _ in range(trials):
        t0 = time.perf_counter()
        r = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return out, r


def summary(times, n):
    ms = [1000 * t / n for t in times]
    return {"ms_per_image_mean": round(statistics.mean(ms), 3),
            "ms_per_image_sd": round(statistics.stdev(ms), 3) if len(ms) > 1 else 0.0,
            "ms_per_image_min": round(min(ms), 3), "images_per_s": round(n / statistics.mean(times), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--steps", default="10,50,100,250")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads; 1 approximates Render's free tier")
    ap.add_argument("--out", default="artifacts/sampling_speed.json")
    a = ap.parse_args()

    m = load_models()
    torch.set_num_threads(a.threads)
    dev = a.device
    vae, unet = m.vae.to(dev), m.unet.to(dev)
    n = a.batch
    res = {"device": dev, "torch": torch.__version__, "machine": platform.processor() or platform.machine(),
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "threads": a.threads,
           "batch": n, "trials": a.trials, "weights_trained": {"vae": m.vae_trained, "ddpm": m.ddpm_trained},
           "results": {}}

    with torch.no_grad():
        t, imgs = timed(lambda: vae.decode(torch.randn(n, vae.latent_dim, device=dev)).cpu(), a.trials)
    res["results"]["vae"] = summary(t, n)
    pt, _ = timed(lambda: [png_bytes(i) for i in imgs], a.trials)
    res["png_encode_ms_per_image"] = summary(pt, n)["ms_per_image_mean"]
    print("vae", res["results"]["vae"])

    for s in [int(x) for x in a.steps.split(",")]:
        t, _ = timed(lambda: m.diffusion.sample(unet, n, steps=s, seeds=list(range(n)))[0], a.trials)
        res["results"][f"ddpm_{s}_steps"] = summary(t, n)
        print(f"ddpm {s:4d} steps", res["results"][f"ddpm_{s}_steps"])

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = a.out.replace(".json", f"_{dev}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

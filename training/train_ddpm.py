"""Train the DDPM on PneumoniaMNIST.

    python -m training.train_ddpm --iters 40000 --out weights/ddpm.pt

Uses an EMA of the weights for sampling (standard for DDPMs; it is what makes
samples stable late in training).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from genstudio.data import get_loaders
from genstudio.models import Diffusion, UNet
from genstudio.utils import file_sha256, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="weights/ddpm.pt")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU")
    ap.add_argument("--save-every", type=int, default=2000, help="write a resumable checkpoint every N iterations")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.ckpt if it exists")
    a = ap.parse_args()

    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.artifacts, exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    train_dl, _, _ = get_loaders(a.batch_size, a.data, seed=a.seed)

    model = UNet(base=a.base).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diff = Diffusion(a.timesteps)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and dev == "cuda")

    hist = {"iter": [], "loss": []}
    it, run, t0, prev, it0 = 0, 0.0, time.time(), 0.0, 0
    ckpt_path = a.out + ".ckpt"
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        it, hist, prev = ck["it"], ck["hist"], ck.get("elapsed", 0.0)
        torch.set_rng_state(ck["rng"])
        print(f"resumed from {ckpt_path} at iteration {it}")
    it0 = it
    while it < a.iters:
        for x, _ in train_dl:
            x = x.to(dev) * 2 - 1
            with torch.autocast(dev, enabled=a.amp and dev == "cuda"):
                loss = diff.p_losses(model, x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
            run += loss.item(); it += 1
            if it % a.log_every == 0:
                hist["iter"].append(it); hist["loss"].append(run / a.log_every)
                el = time.time() - t0
                print(f"iter {it:6d}  noise-MSE {run / a.log_every:.4f}  {prev + el:6.0f}s  "
                      f"({1000 * el / max(1, it - it0):.0f} ms/iter)")
                run = 0.0
            if a.save_every and it % a.save_every == 0:
                torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "it": it, "hist": hist, "rng": torch.get_rng_state(),
                            "elapsed": prev + time.time() - t0}, ckpt_path)
            if it >= a.iters:
                break
    dur = prev + time.time() - t0
    torch.save({"state_dict": ema.state_dict(), "config": {"base": a.base, "timesteps": a.timesteps}}, a.out)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(hist["iter"], hist["loss"]); ax.set_yscale("log")
    ax.set_xlabel("iteration"); ax.set_ylabel("noise-prediction MSE"); ax.set_title("DDPM training loss")
    fig.tight_layout(); fig.savefig(f"{a.artifacts}/ddpm_loss.png", dpi=130)

    seeds = list(range(a.seed, a.seed + 64))
    imgs, traj = diff.sample(ema, 64, steps=a.timesteps, seeds=seeds, trajectory_every=50)
    save_image(imgs, f"{a.artifacts}/ddpm_samples.png", nrow=8)
    save_image(torch.cat(traj), f"{a.artifacts}/ddpm_trajectory.png", nrow=len(traj))

    meta = {
        "model_family": "ddpm", "run_name": f"ddpm-pneumonia28-seed{a.seed}",
        "hyperparameters": {**{k: v for k, v in vars(a).items() if k not in ("data", "out", "artifacts", "log_every")},
                            "beta_schedule": "linear 1e-4..0.02", "objective": "simple eps-MSE",
                            "params": sum(p.numel() for p in model.parameters())},
        "training_duration": dur, "final_loss": hist["loss"][-1] if hist["loss"] else None,
        "seed": a.seed, "device": dev, "weights_sha256": file_sha256(a.out),
    }
    json.dump(hist, open(f"{a.artifacts}/ddpm_history.json", "w"), indent=1)
    json.dump(meta, open(f"{a.artifacts}/ddpm_run.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

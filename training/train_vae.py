"""Train the VAE on PneumoniaMNIST and save weights + ELBO curve + sample galleries.

    python -m training.train_vae --epochs 60 --out weights/vae.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from genstudio.data import get_loaders
from genstudio.models import VAE, vae_loss
from genstudio.utils import file_sha256, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=8, help="early stop on val ELBO")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="weights/vae.pt")
    ap.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args()

    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.artifacts, exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    train_dl, val_dl, test_dl = get_loaders(a.batch_size, a.data, seed=a.seed)

    model = VAE(latent_dim=a.latent_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    hist = {"epoch": [], "train_elbo": [], "train_recon": [], "train_kl": [], "val_elbo": []}
    best, bad, t0 = float("inf"), 0, time.time()

    for ep in range(1, a.epochs + 1):
        model.train()
        tot = rec = kl = n = 0.0
        for x, _ in train_dl:
            x = x.to(dev)
            logits, mu, logvar = model(x)
            loss, r, k = vae_loss(logits, x, mu, logvar, a.beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); rec += r.item(); kl += k.item(); n += 1
        model.eval()
        with torch.no_grad():
            v_tot = 0.0
            for xv, _ in val_dl:
                xv = xv.to(dev)
                lv, mv, lvv = model(xv)
                v_tot += vae_loss(lv, xv, mv, lvv, a.beta)[0].item()
            v = v_tot / len(val_dl)
        sched.step(v)
        # ELBO = -loss (nats per image). We plot the ELBO itself, higher is better.
        hist["epoch"].append(ep); hist["train_elbo"].append(-tot / n); hist["train_recon"].append(rec / n)
        hist["train_kl"].append(kl / n); hist["val_elbo"].append(-v)
        print(f"epoch {ep:3d}  train ELBO {-tot/n:9.2f}  recon {rec/n:8.2f}  KL {kl/n:6.2f}  val ELBO {-v:9.2f}")
        if v < best - 0.1:
            best, bad = v, 0
            torch.save({"state_dict": model.state_dict(), "config": {"latent_dim": a.latent_dim}}, a.out)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep}: val ELBO has not improved for {a.patience} epochs")
                break
    dur = time.time() - t0

    ckpt = torch.load(a.out, map_location=dev)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["epoch"], hist["train_elbo"], label="train ELBO")
    ax[0].plot(hist["epoch"], hist["val_elbo"], label="val ELBO")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("ELBO (nats / image)"); ax[0].legend(); ax[0].set_title("VAE ELBO")
    ax[1].plot(hist["epoch"], hist["train_recon"], label="reconstruction NLL")
    ax[1].plot(hist["epoch"], hist["train_kl"], label="KL(q||p)")
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title("ELBO terms")
    fig.tight_layout(); fig.savefig(f"{a.artifacts}/vae_elbo.png", dpi=130)

    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        z = torch.randn(64, a.latent_dim, generator=g).to(dev)
        save_image(model.decode(z).cpu(), f"{a.artifacts}/vae_samples.png", nrow=8)
        xt = next(iter(test_dl))[0][:32].to(dev)
        recon = torch.sigmoid(model.decode_logits(model.encode(xt)[0])).cpu()
        save_image(torch.cat([xt.cpu(), recon]), f"{a.artifacts}/vae_reconstructions.png", nrow=8)
        # a few held-out X-rays for the Streamlit 'Reconstruct' tab (public CC BY 4.0 data)
        os.makedirs("ui/examples", exist_ok=True)
        for i in range(8):
            save_image(xt[i].cpu(), f"ui/examples/test_xray_{i}.png")

    meta = {
        "model_family": "vae", "run_name": f"vae-pneumonia28-seed{a.seed}",
        "hyperparameters": {**{k: v for k, v in vars(a).items() if k not in ("data", "out", "artifacts")},
                            "likelihood": "Bernoulli (BCE)", "params": sum(p.numel() for p in model.parameters())},
        "training_duration": dur, "final_loss": best, "seed": a.seed, "device": dev,
        "weights_sha256": file_sha256(a.out), "epochs_run": len(hist["epoch"]),
    }
    json.dump(hist, open(f"{a.artifacts}/vae_history.json", "w"), indent=1)
    json.dump(meta, open(f"{a.artifacts}/vae_run.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

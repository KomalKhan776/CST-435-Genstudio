"""Load the two trained models (or clearly-flagged untrained fallbacks)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import torch

from .models import VAE, Diffusion, UNet
from .utils import file_sha256

WEIGHTS_DIR = os.getenv("GENSTUDIO_WEIGHTS_DIR", os.path.join(os.path.dirname(__file__), "..", "weights"))
ARTIFACTS_DIR = os.getenv("GENSTUDIO_ARTIFACTS_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts"))


@dataclass
class Loaded:
    vae: VAE
    unet: UNet
    diffusion: Diffusion
    vae_sha: str
    ddpm_sha: str
    vae_trained: bool
    ddpm_trained: bool
    run_meta: dict = field(default_factory=dict)


def _load(path: str, build, key: str):
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        m = build(ckpt.get("config", {}))
        m.load_state_dict(ckpt["state_dict"])
        return m.eval(), file_sha256(path), True
    torch.manual_seed(0)  # deterministic untrained fallback for tests / CI
    return build({}).eval(), "0" * 64, False


def load_models(weights_dir: Optional[str] = None) -> Loaded:
    torch.set_num_threads(max(1, int(os.getenv("TORCH_THREADS", "1"))))
    wd = weights_dir or WEIGHTS_DIR
    vae, vsha, vt = _load(os.path.join(wd, "vae.pt"), lambda c: VAE(latent_dim=c.get("latent_dim", 16)), "vae")
    unet, dsha, dt = _load(os.path.join(wd, "ddpm.pt"), lambda c: UNet(base=c.get("base", 32)), "ddpm")
    T = 1000
    p = os.path.join(wd, "ddpm.pt")
    if dt:
        T = torch.load(p, map_location="cpu", weights_only=True).get("config", {}).get("timesteps", 1000)
    meta = {}
    for fam in ("vae", "ddpm", "gan"):
        f = os.path.join(ARTIFACTS_DIR, f"{fam}_run.json")
        if os.path.exists(f):
            meta[fam] = json.load(open(f))
    return Loaded(vae, unet, Diffusion(T), vsha, dsha, vt, dt, meta)

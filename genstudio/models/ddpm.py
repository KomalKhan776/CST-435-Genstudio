"""Small DDPM for 28x28 grayscale images, following The Annotated Diffusion Model.

* Forward process q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I), linear beta schedule.
* The network eps_theta(x_t, t) predicts the added noise; the training loss is the
  "simple" objective  E || eps - eps_theta(x_t, t) ||^2  (Ho et al., 2020).
* Sampling supports fewer steps than training by *respacing* the schedule
  (Nichol & Dhariwal, 2021): we pick a strided subset of timesteps and recompute
  the betas so that the cumulative alphas match, then run ancestral DDPM sampling.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- network
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int, groups: int = 8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x).flatten(2).transpose(1, 2)
        y, _ = self.attn(y, y, y, need_weights=False)
        return x + y.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """28 -> 14 -> 7 U-Net with attention at 7x7. About 1.3M params at base=32 (small enough for CPU inference on Render)."""

    def __init__(self, base: int = 32, mults: Sequence[int] = (1, 2, 4)):
        super().__init__()
        tdim = base * 4
        self.temb = nn.Sequential(SinusoidalPosEmb(base), nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        chs = [base * m for m in mults]
        self.inc = nn.Conv2d(1, chs[0], 3, padding=1)
        self.down1 = ResBlock(chs[0], chs[0], tdim)
        self.ds1 = nn.Conv2d(chs[0], chs[1], 4, 2, 1)       # 14
        self.down2 = ResBlock(chs[1], chs[1], tdim)
        self.ds2 = nn.Conv2d(chs[1], chs[2], 4, 2, 1)       # 7
        self.mid1 = ResBlock(chs[2], chs[2], tdim)
        self.mid_attn = Attention(chs[2])
        self.mid2 = ResBlock(chs[2], chs[2], tdim)
        self.us2 = nn.ConvTranspose2d(chs[2], chs[1], 4, 2, 1)   # 14
        self.up2 = ResBlock(chs[1] * 2, chs[1], tdim)
        self.us1 = nn.ConvTranspose2d(chs[1], chs[0], 4, 2, 1)   # 28
        self.up1 = ResBlock(chs[0] * 2, chs[0], tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv2d(chs[0], 1, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(t)
        h0 = self.down1(self.inc(x), te)
        h1 = self.down2(self.ds1(h0), te)
        m = self.ds2(h1)
        m = self.mid2(self.mid_attn(self.mid1(m, te)), te)
        u = self.up2(torch.cat([self.us2(m), h1], 1), te)
        u = self.up1(torch.cat([self.us1(u), h0], 1), te)
        return self.out(u)


# ----------------------------------------------------------------------------- diffusion
class Diffusion:
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        self.T = timesteps
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, 0)

    # images live in [-1, 1] inside the diffusion process
    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        abar = self.alphas_cumprod.to(x0.device)[t].float()[:, None, None, None]
        return abar.sqrt() * x0 + (1 - abar).sqrt() * noise

    def p_losses(self, model, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        return F.mse_loss(model(xt, t), noise)

    def respaced(self, steps: int):
        """Return (timesteps, betas) for a strided schedule of `steps` steps."""
        steps = max(1, min(int(steps), self.T))
        ts = torch.linspace(0, self.T - 1, steps).round().long().unique()
        abar = self.alphas_cumprod[ts]
        prev = torch.cat([torch.ones(1, dtype=abar.dtype), abar[:-1]])
        betas = (1 - abar / prev).clamp(max=0.999)
        return ts, betas

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        n: int,
        steps: Optional[int] = None,
        seeds: Optional[Sequence[int]] = None,
        trajectory_every: int = 0,
        progress: Optional[Callable[[int, int], None]] = None,
    ):
        """Ancestral sampling. Each image i gets its own torch.Generator seeded with
        seeds[i], so a single sample can be regenerated from its manifest alone.

        Returns (images in [0,1] of shape (n,1,28,28), trajectory list of tensors for image 0).
        """
        model.eval()
        device = next(model.parameters()).device
        ts, betas = self.respaced(steps or self.T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        gens = [torch.Generator(device="cpu").manual_seed(int(s)) for s in (seeds or range(n))]

        def noise_like():
            return torch.stack([torch.randn(1, 28, 28, generator=g) for g in gens]).to(device)

        x = noise_like()
        traj = []
        K = len(ts)
        for i in reversed(range(K)):
            t = torch.full((n,), int(ts[i]), device=device, dtype=torch.long)
            eps = model(x, t)
            a, ab, b = alphas[i].item(), abar[i].item(), betas[i].item()
            mean = (x - b / math.sqrt(1 - ab) * eps) / math.sqrt(a)
            if i > 0:
                var = b * (1 - abar[i - 1].item()) / (1 - ab)   # posterior variance beta-tilde
                x = mean + math.sqrt(var) * noise_like()
            else:
                x = mean
            x = x.clamp(-1.5, 1.5)
            if trajectory_every and ((K - 1 - i) % trajectory_every == 0 or i == 0):
                traj.append(((x[0:1].clamp(-1, 1) + 1) / 2).cpu())
            if progress:
                progress(K - i, K)
        return ((x.clamp(-1, 1) + 1) / 2).cpu(), traj

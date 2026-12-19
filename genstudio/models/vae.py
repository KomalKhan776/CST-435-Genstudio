"""Small convolutional VAE for 28x28 grayscale chest X-rays.

Encoder q_phi(z|x) = N(mu, diag(sigma^2)); decoder p_theta(x|z) is a Bernoulli
on each pixel (pixels are intensities in [0, 1]), so the reconstruction term of
the ELBO is a binary cross-entropy summed over pixels.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16, base: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, base, 4, 2, 1), nn.BatchNorm2d(base), nn.LeakyReLU(0.2),          # 14x14
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.BatchNorm2d(base * 2), nn.LeakyReLU(0.2),  # 7x7
            nn.Conv2d(base * 2, base * 4, 3, 1, 1), nn.BatchNorm2d(base * 4), nn.LeakyReLU(0.2),
            nn.Flatten(),
        )
        feat = base * 4 * 7 * 7
        self.fc_mu = nn.Linear(feat, latent_dim)
        self.fc_logvar = nn.Linear(feat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, feat)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (base * 4, 7, 7)),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.BatchNorm2d(base * 2), nn.ReLU(),  # 14
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.BatchNorm2d(base), nn.ReLU(),          # 28
            nn.Conv2d(base, 1, 3, 1, 1),
        )

    def encode(self, x: torch.Tensor):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(self.fc_dec(z))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.decode_logits(z))

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode_logits(z), mu, logvar


def vae_loss(logits, x, mu, logvar, beta: float = 1.0):
    """Negative ELBO per image = reconstruction NLL + beta * KL(q(z|x) || N(0, I)).

    Returns (loss, recon, kl), all averaged over the batch.
    """
    b = x.size(0)
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / b
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / b
    return recon + beta * kl, recon, kl

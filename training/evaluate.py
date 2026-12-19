"""FID / IS evaluation with torch-fidelity, plus 95% bootstrap intervals.

    python -m training.evaluate --n 5000 --ddpm-steps 1000 --bootstrap 200

Headline numbers come from torch-fidelity's FID/IS metric functions applied to
torch-fidelity's Inception-v3 ('inception-v3-compat') features. Bootstrap intervals
reuse the same features and
resample generated images with replacement, so they reflect sampling noise of the
generated set (the reference statistics are held fixed).

Inputs: grayscale 28x28 -> replicated to 3 channels, uint8. torch-fidelity resizes
to 299x299 internally. This is a big domain shift for an ImageNet network; see the
README section "Metric failure modes".
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from genstudio.data import get_datasets, images_only
from genstudio.registry import load_models
from genstudio.utils import seed_everything


class U8(Dataset):
    """(N,1,H,W) float [0,1] -> 3xHxW uint8, the input torch-fidelity expects."""

    def __init__(self, x: torch.Tensor):
        self.x = (x.clamp(0, 1) * 255).round().to(torch.uint8).repeat(1, 3, 1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


_FE = None


def extractor(cuda: bool):
    """torch-fidelity's Inception-v3 ('inception-v3-compat', the TF-FID port), created once."""
    global _FE
    if _FE is None:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        _FE = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).eval()
        _FE = _FE.cuda() if cuda else _FE
    return _FE


@torch.no_grad()
def features(x: torch.Tensor, cuda: bool, bs: int = 200):
    """Pool3 (2048-d) features and unbiased logits, extracted once per image set."""
    fe = extractor(cuda)
    d = U8(x)
    f2048, logits = [], []
    for i in range(0, len(d), bs):
        b = d.x[i:i + bs]
        a, l = fe(b.cuda() if cuda else b)
        f2048.append(a.double().cpu()); logits.append(l.double().cpu())
    return torch.cat(f2048), torch.cat(logits)


def headline(gen_f, gen_logits, ref_f) -> dict:
    """FID and IS computed by torch-fidelity's own metric functions from the features above
    (identical to torch_fidelity.calculate_metrics, without re-running Inception)."""
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
    from torch_fidelity.metric_isc import isc_features_to_metric

    fid = fid_statistics_to_metric(fid_features_to_statistics(gen_f), fid_features_to_statistics(ref_f), False)
    isc = isc_features_to_metric(gen_logits, splits=10, shuffle=True, rng_seed=2020)
    return {"fid": float(fid["frechet_inception_distance"]),
            "is_mean": float(isc["inception_score_mean"]), "is_std": float(isc["inception_score_std"])}


def _sym_sqrt(m: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh(m)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def fid_from_feats(f1: torch.Tensor, mu2: torch.Tensor, s2_sqrt: torch.Tensor, tr_s2: float) -> float:
    """FID with tr sqrt(S1 S2) = sum sqrt(eig(S2^1/2 S1 S2^1/2)): a symmetric eigenproblem,
    much faster than scipy.linalg.sqrtm and exact for PSD covariances. Runs on GPU if available."""
    mu1 = f1.mean(0)
    s1 = torch.cov(f1.T)
    eig = torch.linalg.eigvalsh(s2_sqrt @ s1 @ s2_sqrt).clamp_min(0)
    return float(((mu1 - mu2) ** 2).sum() + torch.trace(s1) + tr_s2 - 2 * eig.sqrt().sum())


def is_from_logits(logits: torch.Tensor, splits: int = 10) -> float:
    p = torch.softmax(logits, 1)
    scores = []
    for chunk in p.chunk(splits):
        py = chunk.mean(0, keepdim=True)
        kl = (chunk * (chunk.clamp_min(1e-12).log() - py.clamp_min(1e-12).log())).sum(1).mean()
        scores.append(kl.exp().item())
    return float(np.mean(scores))


def bootstrap(gen_f, gen_logits, ref_f, B: int, seed: int, cuda: bool):
    dev = "cuda" if cuda else "cpu"
    rf = ref_f.to(dev, torch.float64)
    gf = gen_f.to(dev, torch.float64)
    mu2, s2 = rf.mean(0), torch.cov(rf.T)
    s2_sqrt, tr_s2 = _sym_sqrt(s2), float(torch.trace(s2))
    rng = np.random.default_rng(seed)
    fids, iss = [], []
    n = len(gf)
    for b in range(B):
        idx = torch.from_numpy(rng.integers(0, n, n))
        fids.append(fid_from_feats(gf[idx.to(dev)], mu2, s2_sqrt, tr_s2))
        iss.append(is_from_logits(gen_logits[idx]))
        if (b + 1) % 25 == 0:
            print(f"  bootstrap {b + 1}/{B}")
    return {"fid": summarize_boot(fids), "is": summarize_boot(iss)}


def summarize_boot(v):
    v = np.asarray(v)
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1)),
            "percentile": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def point_centered(point: float, se: float):
    """95% normal interval around the full-sample estimate. Used instead of the raw
    percentile interval because resampling with replacement duplicates images, which
    lowers apparent diversity and pushes every bootstrap FID upward (the percentile
    interval can sit entirely above the point estimate)."""
    return [point - 1.96 * se, point + 1.96 * se]


@torch.no_grad()
def generate(m, family: str, n: int, seed: int, ddpm_steps: int, dev: str, bs: int = 500):
    out = []
    for start in range(0, n, bs):
        k = min(bs, n - start)
        seeds = list(range(seed + start, seed + start + k))
        if family == "vae":
            vae = m.vae.to(dev)
            z = torch.stack([torch.randn(vae.latent_dim, generator=torch.Generator().manual_seed(s)) for s in seeds])
            out.append(vae.decode(z.to(dev)).cpu())
        else:
            unet = m.unet.to(dev)
            imgs, _ = m.diffusion.sample(unet, k, steps=ddpm_steps, seeds=seeds)
            out.append(imgs)
        print(f"  {family}: {start + k}/{n}")
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="generated samples per model")
    ap.add_argument("--ddpm-steps", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=200, help="0 disables CIs")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="artifacts/metrics.json")
    ap.add_argument("--families", default="vae,ddpm")
    a = ap.parse_args()

    seed_everything(a.seed)
    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    train, val, test = get_datasets(a.data)
    ref = images_only(train)                       # FID reference: training distribution
    m = load_models()

    results = {"config": vars(a), "reference": "PneumoniaMNIST train split (4,708 images)", "models": {}}

    print("extracting Inception features of the reference set...")
    ref_f, _ = features(ref, cuda)
    from torch_fidelity.metric_fid import fid_features_to_statistics
    st = fid_features_to_statistics(ref_f)
    os.makedirs("artifacts", exist_ok=True)
    np.savez_compressed("artifacts/fid_ref_stats.npz", mu=st["mu"].astype(np.float32),
                        sigma=st["sigma"].astype(np.float32), n=len(ref))  # used by POST /evaluate
    # Baseline that makes the numbers interpretable: real held-out X-rays vs the same reference.
    tf, tl = features(images_only(test), cuda)
    results["baseline_real_test_vs_train"] = headline(tf, tl, ref_f)
    print("real test vs train:", results["baseline_real_test_vs_train"])

    for fam in a.families.split(","):
        t0 = time.time()
        gen = generate(m, fam, a.n, a.seed, a.ddpm_steps, dev)
        gen_s = time.time() - t0
        gf, gl = features(gen, cuda)
        h = headline(gf, gl, ref_f)
        ci = {}
        if a.bootstrap:
            bs = bootstrap(gf, gl, ref_f, a.bootstrap, a.seed, cuda)
            ci = {"fid_ci": point_centered(h["fid"], bs["fid"]["se"]),
                  "is_ci": point_centered(h["is_mean"], bs["is"]["se"]),
                  "bootstrap": {**bs, "B": a.bootstrap,
                                "ci_method": "point estimate ± 1.96 × bootstrap SE (resampling generated images, "
                                             "reference statistics fixed)"}}
        results["models"][fam] = {**h, **ci, "n": a.n, "sampling_seconds_total": round(gen_s, 2),
                                  "sampling_ms_per_image": round(1000 * gen_s / a.n, 3), "device": dev,
                                  **({"ddpm_steps": a.ddpm_steps} if fam == "ddpm" else {})}
        print(fam, results["models"][fam])
        os.makedirs("artifacts", exist_ok=True)
        from torchvision.utils import save_image
        save_image(gen[:64], f"artifacts/{fam}_eval_grid.png", nrow=8)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

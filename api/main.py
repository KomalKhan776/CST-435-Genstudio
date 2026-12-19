"""GenStudio API: VAE + DDPM sampling on PneumoniaMNIST with signed provenance.

Run locally:  uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import List, Optional

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from genstudio import DATASET_NAME, __version__
from genstudio.imaging import b64, decode_upload, png_bytes, sha256_hex, thumbnail_b64
from genstudio.provenance import SIGNATURE_ALG, Signer, verify_manifest
from genstudio.registry import ARTIFACTS_DIR, Loaded, load_models

from .store import MemoryStore, StoreUnavailable, SupabaseStore

RUN_NS = uuid.UUID("6f1c3a52-7d1e-4b8e-9a43-1d1b5c0e9a77")
CLAIM_GENERATOR = f"GenStudio/{__version__} (FastAPI on Render)"

DATASET_CARD = {
    "name": "PneumoniaMNIST (MedMNIST v2)",
    "source": "Kermany et al. 2018, pediatric chest X-rays (Guangzhou Women and Children's Medical Center), "
              "re-released by Yang et al. 2023 (MedMNIST v2), CC BY 4.0",
    "resolution": "28x28 grayscale (downsampled from ~1000 px originals)",
    "splits": {"train": 4708, "val": 524, "test": 624},
    "labels": {"0": "normal", "1": "pneumonia"},
    "class_balance_train": {"normal": 1214, "pneumonia": 3494},
    "labels_used_for_training": False,
    "known_limitations": [
        "Single hospital, pediatric patients aged 1-5: does not represent adults or other scanners.",
        "Class imbalance (about 74% pneumonia) is inherited by unconditional generative models.",
        "28x28 destroys most diagnostic detail; images are only coarsely 'lung-like'.",
    ],
    "intended_use": "Teaching how generative models are trained, evaluated and audited.",
    "out_of_scope": "Any clinical use: diagnosis, triage, or training clinical models without expert review.",
}


# ----------------------------------------------------------------------------- request models
class VAESampleRequest(BaseModel):
    batch_size: int = Field(8, ge=1, le=64)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    latent: Optional[List[float]] = Field(None, description="decode this latent vector (len = latent_dim)")
    latent_b: Optional[List[float]] = Field(None, description="with `latent`: interpolate latent -> latent_b")
    interpolation_steps: int = Field(8, ge=2, le=32)

    @model_validator(mode="after")
    def _check(self):
        if self.latent_b is not None and self.latent is None:
            raise ValueError("latent_b requires latent")
        return self


class EvaluateRequest(BaseModel):
    model: str = Field("vae", pattern="^(vae|ddpm)$")
    n: int = Field(64, ge=16, le=256)
    steps: int = Field(50, ge=1, le=1000, description="DDPM steps (capped like /sample_ddpm)")
    seed: int = Field(0, ge=0, le=2**31 - 1)


class DDPMSampleRequest(BaseModel):
    batch_size: int = Field(4, ge=1, le=16)
    steps: int = Field(50, ge=1, le=1000, description="number of denoising steps (respaced schedule)")
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    return_trajectory: bool = False
    trajectory_every: int = Field(0, ge=0, le=1000, description="K; 0 picks ~10 frames")


# ----------------------------------------------------------------------------- app factory
def default_store():
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if url and key:
        return SupabaseStore(url, key, timeout=float(os.getenv("SUPABASE_TIMEOUT", "5")))
    return MemoryStore()


def create_app(store=None, models: Optional[Loaded] = None, signer: Optional[Signer] = None) -> FastAPI:
    app = FastAPI(title="GenStudio API", version=__version__,
                  description="VAE vs DDPM on PneumoniaMNIST chest X-rays, with C2PA-style signed provenance. "
                              "Synthetic images only. Not for clinical use.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    st = store if store is not None else default_store()
    m = models or load_models()
    sg = signer or Signer.from_env()
    on_gpu = torch.cuda.is_available()
    max_steps = int(os.getenv("MAX_DDPM_STEPS", str(m.diffusion.T if on_gpu else 100)))
    eval_enabled = os.getenv("ENABLE_EVALUATION", "0") == "1"
    infer_lock = threading.Semaphore(int(os.getenv("MAX_CONCURRENT_INFERENCE", "1")))
    started = time.time()

    def run_row(fam: str) -> dict:
        meta = m.run_meta.get(fam, {})
        name = meta.get("run_name", f"{fam}-pneumonia28-{'trained' if getattr(m, fam + '_trained') else 'untrained'}")
        return {"id": str(uuid.uuid5(RUN_NS, name)), "model_family": fam, "run_name": name, "dataset": DATASET_NAME,
                "hyperparameters": meta.get("hyperparameters", {}), "training_duration": meta.get("training_duration"),
                "final_loss": meta.get("final_loss"), "seed": meta.get("seed"),
                "weights_sha256": m.vae_sha if fam == "vae" else m.ddpm_sha, "device": meta.get("device")}

    runs = {f: run_row(f) for f in ("vae", "ddpm")}
    ensured: set[str] = set()

    def ensure(fam: str):
        if fam not in ensured:
            st.ensure_run(runs[fam])
            ensured.add(fam)

    def log(fam: str, img: torch.Tensor, *, endpoint: str, seed, params: dict, kind: str = "sample",
            input_sha: Optional[str] = None, action: str = "c2pa.created") -> dict:
        png = png_bytes(img)
        h = sha256_hex(png)
        sid = str(uuid.uuid4())
        manifest = sg.build_and_sign(instance_id=sid, sample_hash=h, model_family=fam, run_id=runs[fam]["id"],
                                     weights_sha256=runs[fam]["weights_sha256"], endpoint=endpoint, seed=seed,
                                     parameters=params, claim_generator=CLAIM_GENERATOR, action=action,
                                     input_sha256=input_sha)
        srow = {"id": sid, "run_id": runs[fam]["id"], "kind": kind, "sample_hash": h, "generation_seed": seed,
                "denoising_steps_or_latent_summary": params, "thumbnail_b64": thumbnail_b64(img),
                "input_sha256": input_sha}
        mrow = {"sample_id": sid, "signed_manifest_json": manifest, "signature_alg": SIGNATURE_ALG,
                "public_key_fingerprint": sg.fingerprint, "signed_at": manifest["created_at"]}
        logged = True
        try:
            ensure(fam)
            st.insert_sample_with_manifest(srow, mrow)
        except StoreUnavailable:
            logged = False
            if hasattr(st, "pending"):
                st.pending.append((srow, mrow))
        return {"sample_id": sid, "image_png_b64": b64(png), "sample_hash": h, "seed": seed,
                "parameters": params, "logged": logged, "manifest": manifest}

    def pick_seed(seed):
        return int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())

    # ------------------------------------------------------------------------- endpoints
    @app.get("/healthz")
    def healthz():
        db = st.healthy()
        return {"status": "ok", "db": "up" if db else "down", "store": st.name,
                "pending_writes": len(getattr(st, "pending", [])), "uptime_s": round(time.time() - started, 1)}

    @app.get("/version")
    def version():
        return {"version": __version__, "git_commit": os.getenv("RENDER_GIT_COMMIT", os.getenv("GIT_COMMIT", "dev")),
                "dataset": DATASET_NAME, "device": "cuda" if on_gpu else "cpu",
                "models": {"vae": {"weights_sha256": m.vae_sha, "trained": m.vae_trained,
                                   "latent_dim": m.vae.latent_dim, "run_id": runs["vae"]["id"]},
                           "ddpm": {"weights_sha256": m.ddpm_sha, "trained": m.ddpm_trained,
                                    "train_timesteps": m.diffusion.T, "run_id": runs["ddpm"]["id"]}},
                "limits": {"max_ddpm_steps": max_steps, "vae_max_batch": 64, "ddpm_max_batch": 16},
                "hosted_evaluation": eval_enabled,
                "signing": {"alg": SIGNATURE_ALG, "public_key": sg.public_key_b64,
                            "public_key_fingerprint": sg.fingerprint, "ephemeral": sg.ephemeral}}

    @app.get("/public_key")
    def public_key():
        return {"alg": SIGNATURE_ALG, "public_key": sg.public_key_b64, "fingerprint": sg.fingerprint,
                "ephemeral": sg.ephemeral}

    @app.post("/sample_vae")
    def sample_vae(req: VAESampleRequest):
        t0 = time.time()
        d = m.vae.latent_dim
        for v in (req.latent, req.latent_b):
            if v is not None and len(v) != d:
                raise HTTPException(422, f"latent vectors must have length {d}")
        out, latents = [], []
        with infer_lock, torch.no_grad():
            if req.latent is not None and req.latent_b is not None:
                za, zb = torch.tensor(req.latent), torch.tensor(req.latent_b)
                alphas = torch.linspace(0, 1, req.interpolation_steps)
                z = torch.stack([(1 - a) * za + a * zb for a in alphas])
                imgs = m.vae.decode(z)
                for i, (a, img) in enumerate(zip(alphas, imgs)):
                    params = {"mode": "interpolation", "alpha": round(float(a), 4), "index": i,
                              "latent_dim": d, "latent_a_head": [round(x, 3) for x in req.latent[:4]],
                              "latent_b_head": [round(x, 3) for x in req.latent_b[:4]]}
                    out.append(log("vae", img, endpoint="/sample_vae", seed=None, params=params, kind="interpolation"))
                    latents.append(z[i].tolist())
            else:
                base = pick_seed(req.seed)
                if req.latent is not None:
                    zs, seeds = [torch.tensor(req.latent)], [None]
                else:
                    seeds = [base + i for i in range(req.batch_size)]
                    zs = [torch.randn(d, generator=torch.Generator().manual_seed(s)) for s in seeds]
                z = torch.stack(zs)
                imgs = m.vae.decode(z)
                for s, zi, img in zip(seeds, z, imgs):
                    params = {"mode": "prior" if s is not None else "given_latent", "latent_dim": d,
                              "z_norm": round(float(zi.norm()), 4), "z_head": [round(float(x), 3) for x in zi[:4]]}
                    out.append(log("vae", img, endpoint="/sample_vae", seed=s, params=params))
                    latents.append(zi.tolist())
        for o, zl in zip(out, latents):
            o["latent"] = zl
        return {"model": "vae", "run_id": runs["vae"]["id"], "count": len(out),
                "elapsed_ms": round((time.time() - t0) * 1000, 1), "samples": out}

    @app.post("/sample_ddpm")
    def sample_ddpm(req: DDPMSampleRequest):
        t0 = time.time()
        steps = min(req.steps, max_steps, m.diffusion.T)
        base = pick_seed(req.seed)
        seeds = [base + i for i in range(req.batch_size)]
        K = req.trajectory_every or max(1, steps // 10)
        with infer_lock:
            imgs, traj = m.diffusion.sample(m.unet, req.batch_size, steps=steps, seeds=seeds,
                                            trajectory_every=K if req.return_trajectory else 0)
        actual_steps = len(m.diffusion.respaced(steps)[0])
        out = []
        for s, img in zip(seeds, imgs):
            params = {"denoising_steps": actual_steps, "steps_requested": req.steps, "train_timesteps": m.diffusion.T,
                      "schedule": "linear-beta respaced", "sampler": "ancestral DDPM"}
            out.append(log("ddpm", img, endpoint="/sample_ddpm", seed=s, params=params))
        resp = {"model": "ddpm", "run_id": runs["ddpm"]["id"], "count": len(out), "steps_requested": req.steps,
                "steps_used": actual_steps, "capped": req.steps > max_steps, "max_steps": max_steps,
                "elapsed_ms": round((time.time() - t0) * 1000, 1), "samples": out}
        if req.return_trajectory:
            resp["trajectory"] = {"every_k": K, "sample_index": 0,
                                  "frames_png_b64": [b64(png_bytes(f[0])) for f in traj]}
        return resp

    @app.post("/reconstruct_vae")
    async def reconstruct_vae(file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > 5 * 1024 * 1024:
            raise HTTPException(413, "image too large (5 MB max)")
        try:
            x = decode_upload(data)
        except Exception:
            raise HTTPException(422, "could not decode image")
        input_sha = sha256_hex(data)  # only the hash of the user's upload is ever logged
        with infer_lock, torch.no_grad():
            mu, _ = m.vae.encode(x)
            rec = m.vae.decode(mu)[0]
        params = {"mode": "reconstruction", "latent_dim": m.vae.latent_dim,
                  "mu_head": [round(float(v), 3) for v in mu[0, :4]], "input_preprocess": "grayscale, bilinear 28x28"}
        o = log("vae", rec, endpoint="/reconstruct_vae", seed=None, params=params, kind="reconstruction",
                input_sha=input_sha, action="c2pa.edited")
        o["input_png_b64"] = b64(png_bytes(x[0]))  # returned to the caller, never stored
        o["input_sha256"] = input_sha
        return o

    @app.get("/samples")
    def samples(limit: int = Query(50, ge=1, le=500)):
        try:
            return {"source": st.name, "samples": st.recent_samples(limit)}
        except StoreUnavailable as e:
            raise HTTPException(503, f"sample audit store unavailable: {e}")

    @app.get("/metrics")
    def metrics():
        local = {}
        p = os.path.join(ARTIFACTS_DIR, "metrics.json")
        if os.path.exists(p):
            local = json.load(open(p))
        try:
            rows, source = st.list_runs(), st.name
        except StoreUnavailable:
            rows, source = [], "unavailable"
        if not rows:  # fall back to the evaluation artifacts committed with the weights
            source = source if source == "unavailable" else "artifacts"
            rows = []
            for fam, r in runs.items():
                mm = local.get("models", {}).get(fam, {})
                rows.append({**r, "fid": mm.get("fid"), "inception_score": mm.get("is_mean"),
                             "fid_ci_low": (mm.get("fid_ci") or [None])[0], "fid_ci_high": (mm.get("fid_ci") or [None, None])[1],
                             "is_ci_low": (mm.get("is_ci") or [None])[0], "is_ci_high": (mm.get("is_ci") or [None, None])[1]})
        return {"source": source, "runs": rows, "dataset_card": DATASET_CARD,
                "baseline_real_test_vs_train": local.get("baseline_real_test_vs_train"),
                "evaluation": {"fid": "torch-fidelity, inception-v3-compat pool3 features, vs train split",
                               "is": "torch-fidelity, 10 splits (weak for X-rays, see README)",
                               "ci": "95% percentile bootstrap over generated samples",
                               "n": local.get("config", {}).get("n")}}

    @app.get("/provenance/{sample_id}")
    def provenance(sample_id: uuid.UUID):
        try:
            row = st.get_manifest(str(sample_id))
        except StoreUnavailable as e:
            raise HTTPException(503, f"provenance store unavailable: {e}")
        if not row:
            raise HTTPException(404, "no manifest for that sample_id")
        man = row["signed_manifest_json"]
        if isinstance(man, str):
            man = json.loads(man)
        return {"sample_id": str(sample_id), "signature_alg": row.get("signature_alg"), "signed_at": row.get("signed_at"),
                "manifest": man, "verification": verify_manifest(man, trusted_public_key_b64=sg.public_key_b64)}

    @app.post("/evaluate")
    def evaluate(req: EvaluateRequest):
        """Small-n hosted FID/IS check with torch-fidelity against the training-set statistics
        saved by training/evaluate.py. Off by default: Inception-v3 needs roughly 300 MB more RAM
        than Render's free 512 MB instance has to spare. Headline numbers come from the offline run."""
        if not eval_enabled:
            raise HTTPException(503, "hosted evaluation is disabled on this instance (ENABLE_EVALUATION=0); "
                                     "see GET /metrics for the offline torch-fidelity results")
        import numpy as np

        ref_path = os.path.join(ARTIFACTS_DIR, "fid_ref_stats.npz")
        if not os.path.exists(ref_path):
            raise HTTPException(503, "reference statistics missing; run training/evaluate.py and commit artifacts/")
        from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
        from torch_fidelity.metric_isc import isc_features_to_metric

        from training.evaluate import features

        t0 = time.time()
        seeds = list(range(req.seed, req.seed + req.n))
        with infer_lock, torch.no_grad():
            if req.model == "vae":
                z = torch.stack([torch.randn(m.vae.latent_dim, generator=torch.Generator().manual_seed(s)) for s in seeds])
                imgs = m.vae.decode(z)
                steps = None
            else:
                steps = min(req.steps, max_steps)
                imgs, _ = m.diffusion.sample(m.unet, req.n, steps=steps, seeds=seeds)
            gen_s = time.time() - t0
            f2048, logits = features(imgs, cuda=on_gpu, bs=16)
        ref = np.load(ref_path)
        fid = fid_statistics_to_metric(fid_features_to_statistics(f2048),
                                       {"mu": ref["mu"].astype(np.float64), "sigma": ref["sigma"].astype(np.float64)},
                                       False)["frechet_inception_distance"]
        isc = isc_features_to_metric(logits, splits=min(10, req.n // 8), shuffle=True, rng_seed=2020)
        return {"model": req.model, "n": req.n, "seed": req.seed, "ddpm_steps": steps,
                "fid": float(fid), "inception_score_mean": float(isc["inception_score_mean"]),
                "inception_score_std": float(isc["inception_score_std"]),
                "reference": f"PneumoniaMNIST train split statistics (n={int(ref['n'])})",
                "generation_seconds": round(gen_s, 2), "total_seconds": round(time.time() - t0, 2),
                "caveat": "Small-n FID is biased upward and noisy. Compare only with other runs at the same n; "
                          "the headline numbers in /metrics use n=5000."}

    @app.post("/admin/flush")
    def flush():
        try:
            return {"flushed": st.flush(), "pending": len(getattr(st, "pending", []))}
        except StoreUnavailable as e:
            raise HTTPException(503, str(e))

    return app


app = create_app() if os.getenv("GENSTUDIO_NO_AUTOAPP") != "1" else None

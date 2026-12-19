"""GenStudio UI (Streamlit Cloud). Talks to the FastAPI service on Render and reads
the audit trail straight from Supabase with the anon key (read-only by RLS)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import time

import pandas as pd
import requests
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from genstudio.provenance import verify_manifest  # noqa: E402  (cryptography only, no torch)


def secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


API = secret("API_URL", "http://localhost:8000").rstrip("/")
SB_URL = secret("SUPABASE_URL").rstrip("/")
SB_ANON = secret("SUPABASE_ANON_KEY")
ART = os.path.join(ROOT, "artifacts")

st.set_page_config(page_title="GenStudio: VAE vs DDPM on chest X-rays", page_icon="🫁", layout="wide")


# ----------------------------------------------------------------------------- API helpers
class ApiError(RuntimeError):
    pass


def _call(method: str, path: str, *, retries: int = 3, timeout: float = 120, **kw):
    """Retries cover Render free-tier cold starts (the proxy answers 502/503 or the
    connection drops while the container boots, which can take ~30-60 s)."""
    last = None
    for i in range(retries):
        try:
            r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
            if r.status_code in (502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(3 * (i + 1)); continue
            if r.status_code >= 400:
                raise ApiError(f"{r.status_code}: {r.text[:300]}")
            return r.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e.__class__.__name__
            time.sleep(3 * (i + 1))
    raise ApiError(f"API did not answer after {retries} tries ({last}). It may still be waking up; try again.")


def api_get(path, **kw):
    return _call("GET", path, **kw)


def api_post(path, **kw):
    return _call("POST", path, **kw)


def wake_api() -> dict | None:
    if st.session_state.get("api_version"):
        return st.session_state["api_version"]
    with st.status("Waking the model server on Render (free tier sleeps after 15 minutes idle)...",
                   expanded=False) as s:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                r = requests.get(f"{API}/healthz", timeout=10)
                if r.ok:
                    v = requests.get(f"{API}/version", timeout=20).json()
                    st.session_state["api_version"] = v
                    st.session_state["api_health"] = r.json()
                    s.update(label=f"Model server ready in {time.time() - t0:.0f} s", state="complete")
                    return v
            except requests.RequestException:
                pass
            s.write(f"still waiting... {time.time() - t0:.0f} s")
            time.sleep(4)
        s.update(label="Model server did not wake up within 90 s. Sampling tabs will retry.", state="error")
    return None


def png(b64s: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64s)))


def big(img: Image.Image, px: int = 112) -> Image.Image:
    return img.resize((px, px), Image.NEAREST)


def trusted_key() -> str | None:
    k = secret("TRUSTED_PUBLIC_KEY")
    if k:
        return k
    v = st.session_state.get("api_version")
    return v["signing"]["public_key"] if v else None


def gallery(samples: list[dict], cols: int = 8, caption_key: str = "seed"):
    rows = [samples[i:i + cols] for i in range(0, len(samples), cols)]
    for row in rows:
        cs = st.columns(cols)
        for c, s in zip(cs, row):
            c.image(big(png(s["image_png_b64"])), caption=f"{caption_key} {s.get(caption_key)}"
                    if s.get(caption_key) is not None else s["sample_hash"][:8], width="stretch")


def manifest_box(s: dict):
    with st.expander(f"Signed manifest for sample {s['sample_id'][:8]}  ·  logged to Supabase: {s['logged']}"):
        v = verify_manifest(s["manifest"], trusted_key(), base64.b64decode(s["image_png_b64"]))
        st.write(f"Signature valid: **{v['signature']}** · key trusted: **{v['key_trusted']}** · "
                 f"image hash matches: **{v['hash_matches']}**")
        st.json(s["manifest"], expanded=False)


def sb_get(table: str, params: dict):
    if not (SB_URL and SB_ANON):
        raise ApiError("SUPABASE_URL / SUPABASE_ANON_KEY are not set in Streamlit secrets.")
    r = requests.get(f"{SB_URL}/rest/v1/{table}", params=params, timeout=20,
                     headers={"apikey": SB_ANON, "Authorization": f"Bearer {SB_ANON}"})
    if not r.ok:
        raise ApiError(f"Supabase {r.status_code}: {r.text[:200]}")
    return r.json()


# ----------------------------------------------------------------------------- header
st.title("🫁 GenStudio")
st.caption("Comparing a variational autoencoder and a denoising diffusion model on 28×28 pediatric chest X-rays "
           "(PneumoniaMNIST). Every image is synthetic, signed, and logged. **Not for clinical use.**")
version = wake_api()
if version:
    flags = []
    if not version["models"]["vae"]["trained"] or not version["models"]["ddpm"]["trained"]:
        flags.append("⚠️ running with untrained fallback weights")
    if version["signing"]["ephemeral"]:
        flags.append("⚠️ ephemeral signing key (manifests stop verifying after a restart)")
    db = st.session_state.get("api_health", {}).get("db")
    st.caption(f"API {version['version']} · commit `{version['git_commit'][:7]}` · {version['device']} · "
               f"DB {db} · key `{version['signing']['public_key_fingerprint'][:16]}…` " + " ".join(flags))

tabs = st.tabs(["Concepts", "Sample from VAE", "Sample from DDPM", "Reconstruct", "Evaluation",
                "Sample Audit", "Provenance & Model Card"])

# ----------------------------------------------------------------------------- 1. Concepts
with tabs[0]:
    st.header("How the two models learn")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("VAE: the evidence lower bound (ELBO)")
        st.markdown("We want to maximise the likelihood of the data, $\\log p_\\theta(x) = \\log \\int p_\\theta(x\\mid z)p(z)\\,dz$, "
                    "but the integral over every latent $z$ is intractable. The **variational principle** introduces an "
                    "encoder $q_\\phi(z\\mid x)$ that approximates the true posterior and optimises a bound instead.")
        st.latex(r"\log p_\theta(x) = \log \mathbb{E}_{q_\phi(z|x)}\!\left[\frac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\right]"
                 r"\;\ge\; \mathbb{E}_{q_\phi(z|x)}\!\left[\log \frac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\right]"
                 r"\quad\text{(Jensen)}")
        st.latex(r"\mathcal{L}(\theta,\phi;x) = \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction}}"
                 r" - \underbrace{D_{KL}\!\left(q_\phi(z|x)\,\|\,p(z)\right)}_{\text{latent regulariser}}")
        st.markdown("The gap is exact, which tells us what we are giving up:")
        st.latex(r"\log p_\theta(x) - \mathcal{L} = D_{KL}\!\left(q_\phi(z|x)\,\|\,p_\theta(z|x)\right) \ge 0")
        st.markdown("**Why the KL term.** Without it the encoder could place every X-ray at an isolated point in latent "
                    "space and the decoder would memorise them; sampling $z\\sim\\mathcal N(0,I)$ would land in empty space. "
                    "The KL pulls every $q_\\phi(z\\mid x)$ toward the prior, so the latent space is smooth, centred and "
                    "covered, which is what makes random sampling and interpolation work. With a diagonal Gaussian it is closed form:")
        st.latex(r"D_{KL} = -\tfrac12\sum_{j=1}^{d}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)")
        st.markdown("Gradients flow through sampling via the **reparameterisation trick** "
                    "$z = \\mu + \\sigma\\odot\\epsilon,\\ \\epsilon\\sim\\mathcal N(0,I)$. Our decoder is Bernoulli per pixel, so the "
                    "reconstruction term is a binary cross-entropy. Maximising one bound per image with a single decoder pass "
                    "explains both strengths (fast, smooth latent space) and weakness (blurry averages of plausible images).")
    with c2:
        st.subheader("DDPM: forward noise, learned reverse")
        st.markdown("**Forward process (fixed).** Add a little Gaussian noise at each of $T=1000$ steps:")
        st.latex(r"q(x_t\mid x_{t-1}) = \mathcal N\!\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right),\qquad"
                 r"\beta_t\in[10^{-4},\,0.02]")
        st.markdown("Because Gaussians compose, we can jump straight to any step, with $\\alpha_t=1-\\beta_t$ and $\\bar\\alpha_t=\\prod_{s\\le t}\\alpha_s$:")
        st.latex(r"q(x_t\mid x_0) = \mathcal N\!\left(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\right)"
                 r"\;\Longleftrightarrow\; x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon")
        st.markdown("**Reverse process (learned).** For small $\\beta_t$ the reverse step is also near-Gaussian, "
                    "$p_\\theta(x_{t-1}\\mid x_t)=\\mathcal N(\\mu_\\theta(x_t,t),\\sigma_t^2 I)$. The model is trained with the same "
                    "variational bound as the VAE, where the latents are $x_{1:T}$; it splits into per-step KLs against the tractable posterior")
        st.latex(r"q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_t I),\quad"
                 r"\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\Big),\quad"
                 r"\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t")
        st.markdown("Parameterising $\\mu_\\theta$ the same way with a network $\\epsilon_\\theta(x_t,t)$ turns each KL into a "
                    "weighted noise-prediction error. Ho et al. drop the weights to get the **simple loss**:")
        st.latex(r"L_{\text{simple}} = \mathbb{E}_{t,\,x_0,\,\epsilon}\left\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\ t\right)\right\|^2")
        st.markdown("**In plain words.** Training: take a real X-ray, bury it in a random amount of static, and ask the "
                    "network *what static did I add?* Sampling: start from pure static and repeatedly subtract the predicted "
                    "static, adding back a bit of fresh noise, until an X-ray-like image emerges. It is like restoring a photo "
                    "in a thousand tiny passes. That is why it is sharper than a VAE (no averaging, many small corrections) and "
                    "why it is slower (one network call per step). Fewer steps here means a **respaced** schedule: we skip "
                    "timesteps and recompute the betas so the total noise still matches.")
    st.info("Why chest X-rays? Medical imaging is where synthetic data is most promising (teaching sets, augmentation, "
            "privacy-preserving sharing) and where fakes are most dangerous. It makes the provenance story concrete.")

# ----------------------------------------------------------------------------- 2. VAE
with tabs[1]:
    st.header("Sample from the VAE")
    c = st.columns(3)
    n = c[0].slider("Batch size", 1, 64, 16, key="vae_n")
    seed = c[1].number_input("Seed", 0, 2**31 - 1, 42, key="vae_seed")
    if c[2].button("Sample", type="primary", key="vae_go"):
        try:
            st.session_state["vae_out"] = api_post("/sample_vae", json={"batch_size": n, "seed": int(seed)})
        except ApiError as e:
            st.error(str(e))
    out = st.session_state.get("vae_out")
    if out:
        st.caption(f"{out['count']} samples in {out['elapsed_ms']:.0f} ms (one decoder pass)")
        gallery(out["samples"])
        manifest_box(out["samples"][0])

    st.subheader("Latent-space interpolation")
    st.markdown("Two random latent vectors $z_a, z_b$ from the prior, decoded along the straight line "
                "$z(\\alpha)=(1-\\alpha)z_a+\\alpha z_b$. A smooth morph is evidence that the KL term did its job.")
    c = st.columns(4)
    sa = c[0].number_input("Seed A", 0, 2**31 - 1, 3)
    sb = c[1].number_input("Seed B", 0, 2**31 - 1, 2026)
    steps = c[2].slider("Frames", 2, 16, 10)
    if c[3].button("Interpolate", type="primary"):
        try:
            za = api_post("/sample_vae", json={"batch_size": 1, "seed": int(sa)})["samples"][0]["latent"]
            zb = api_post("/sample_vae", json={"batch_size": 1, "seed": int(sb)})["samples"][0]["latent"]
            st.session_state["interp"] = api_post("/sample_vae", json={"latent": za, "latent_b": zb,
                                                                       "interpolation_steps": steps})
        except ApiError as e:
            st.error(str(e))
    it = st.session_state.get("interp")
    if it:
        frames = it["samples"]
        k = st.slider("α (drag to morph)", 0, len(frames) - 1, 0)
        cl, cr = st.columns([1, 3])
        cl.image(big(png(frames[k]["image_png_b64"]), 224), caption=f"α = {frames[k]['parameters']['alpha']}")
        strip = Image.new("L", (28 * len(frames), 28))
        for i, f in enumerate(frames):
            strip.paste(png(f["image_png_b64"]), (28 * i, 0))
        cr.image(strip.resize((56 * len(frames), 56), Image.NEAREST), caption="full path, A → B")

# ----------------------------------------------------------------------------- 3. DDPM
with tabs[2]:
    st.header("Sample from the DDPM")
    max_steps = (version or {}).get("limits", {}).get("max_ddpm_steps", 250)
    train_T = (version or {}).get("models", {}).get("ddpm", {}).get("train_timesteps", 1000)
    st.caption(f"Trained with T = {train_T} steps. This CPU server caps sampling at {max_steps} steps so a request "
               "finishes in seconds; the full 1000-step numbers in the Evaluation tab were computed on a GPU.")
    c = st.columns(4)
    steps = c[0].slider("Denoising steps", 1, int(max_steps), min(50, int(max_steps)))
    n = c[1].slider("Batch size", 1, 16, 4, key="ddpm_n")
    seed = c[2].number_input("Seed", 0, 2**31 - 1, 42, key="ddpm_seed")
    traj = c[3].checkbox("Animate trajectory of sample 1", True)
    if st.button("Sample", type="primary", key="ddpm_go"):
        with st.spinner(f"Running {steps} denoising steps on CPU..."):
            try:
                st.session_state["ddpm_out"] = api_post("/sample_ddpm", json={
                    "batch_size": n, "steps": steps, "seed": int(seed), "return_trajectory": traj,
                    "trajectory_every": max(1, steps // 20)})
            except ApiError as e:
                st.error(str(e))
    out = st.session_state.get("ddpm_out")
    if out:
        if out.get("capped"):
            st.warning(f"Requested {out['steps_requested']} steps; capped to {out['steps_used']} on this CPU server.")
        st.caption(f"{out['count']} samples, {out['steps_used']} steps, {out['elapsed_ms'] / 1000:.1f} s "
                   f"({out['elapsed_ms'] / max(1, out['count']):.0f} ms per image)")
        gallery(out["samples"], cols=min(8, out["count"]))
        if out.get("trajectory"):
            frames = [png(f).resize((168, 168), Image.NEAREST) for f in out["trajectory"]["frames_png_b64"]]
            buf = io.BytesIO()
            frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:] + [frames[-1]] * 6,
                           duration=120, loop=0)
            c1, c2 = st.columns([1, 3])
            c1.image(buf.getvalue(), caption=f"noise → image, every K={out['trajectory']['every_k']} steps")
            strip = Image.new("L", (28 * len(frames), 28))
            for i, f in enumerate(out["trajectory"]["frames_png_b64"]):
                strip.paste(png(f), (28 * i, 0))
            c2.image(strip.resize((48 * len(frames), 48), Image.NEAREST), caption="trajectory, left to right")
        manifest_box(out["samples"][0])

# ----------------------------------------------------------------------------- 4. Reconstruct
with tabs[3]:
    st.header("Reconstruct an image with the VAE")
    st.markdown("Upload any image. It is converted to 28×28 grayscale, encoded to $\\mu_\\phi(x)$, and decoded. "
                "**Only the SHA-256 of your upload is logged**; the upload itself is never stored.")
    examples = sorted(f for f in os.listdir(os.path.join(ROOT, "ui", "examples")) if f.endswith(".png")) \
        if os.path.isdir(os.path.join(ROOT, "ui", "examples")) else []
    up = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
    pick = st.selectbox("...or use a held-out test X-ray", ["(none)"] + examples) if examples else "(none)"
    data = up.getvalue() if up else (open(os.path.join(ROOT, "ui", "examples", pick), "rb").read()
                                     if pick != "(none)" else None)
    if data and st.button("Reconstruct", type="primary"):
        try:
            r = api_post("/reconstruct_vae", files={"file": ("upload.png", data, "image/png")})
            c1, c2, c3 = st.columns([1, 1, 2])
            c1.image(big(png(r["input_png_b64"]), 196), caption="input (28×28)")
            c2.image(big(png(r["image_png_b64"]), 196), caption="VAE reconstruction")
            c3.write(f"Input SHA-256 (logged): `{r['input_sha256']}`")
            c3.write(f"Output SHA-256: `{r['sample_hash']}`")
            c3.caption("Out-of-distribution inputs (a cat, a CT slice) get pulled toward chest-X-ray-like shapes: "
                       "the decoder can only produce what it learned.")
            manifest_box(r)
        except ApiError as e:
            st.error(str(e))

# ----------------------------------------------------------------------------- 5. Evaluation
with tabs[4]:
    st.header("Evaluation")
    try:
        met = api_get("/metrics")
    except ApiError as e:
        met = None
        st.error(str(e))
    if met:
        rows = []
        for r in met["runs"]:
            def ci(lo, hi):
                return f"[{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else "n/a"
            hp = r.get("hyperparameters") or {}
            rows.append({"model": r["model_family"].upper(), "run": r["run_name"],
                         "FID ↓": r.get("fid"), "FID 95% CI": ci(r.get("fid_ci_low"), r.get("fid_ci_high")),
                         "IS ↑": r.get("inception_score"), "IS 95% CI": ci(r.get("is_ci_low"), r.get("is_ci_high")),
                         "train time (min)": round(r["training_duration"] / 60, 1) if r.get("training_duration") else None,
                         "params": hp.get("params"), "seed": r.get("seed")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        base = met.get("baseline_real_test_vs_train")
        if base:
            st.caption(f"Reference floor: real test X-rays vs real train X-rays give FID {base['fid']:.2f} and "
                       f"IS {base['is_mean']:.2f}. A perfect generator would land near these, not at 0 / 1000.")
        st.caption(f"Source: `{met['source']}` · {met['evaluation']['fid']} · CI: {met['evaluation']['ci']}")
        st.warning("Inception Score is reported because the brief asks for it, but it is a poor metric here: the "
                   "Inception network classifies ImageNet objects, and no chest X-ray is a confident ImageNet class. "
                   "IS rewards confident, diverse ImageNet predictions, so it says little about X-ray realism.")

    st.subheader("Side-by-side gallery (same seeds)")
    c = st.columns(3)
    n = c[0].slider("Images per model", 4, 16, 8, key="cmp_n")
    seed = c[1].number_input("Seed", 0, 2**31 - 1, 7, key="cmp_seed")
    if c[2].button("Generate both", type="primary"):
        try:
            v = api_post("/sample_vae", json={"batch_size": n, "seed": int(seed)})
            d = api_post("/sample_ddpm", json={"batch_size": n, "steps": int(max_steps), "seed": int(seed)})
            st.session_state["cmp"] = (v, d)
        except ApiError as e:
            st.error(str(e))
    if st.session_state.get("cmp"):
        v, d = st.session_state["cmp"]
        l, r = st.columns(2)
        with l:
            st.markdown(f"**VAE** · {v['elapsed_ms'] / n:.1f} ms / image")
            gallery(v["samples"], cols=4)
        with r:
            st.markdown(f"**DDPM** ({d['steps_used']} steps) · {d['elapsed_ms'] / n:.0f} ms / image")
            gallery(d["samples"], cols=4)
    st.subheader("Training curves and offline galleries")
    figs = [("vae_elbo.png", "VAE ELBO over training"), ("ddpm_loss.png", "DDPM noise-prediction loss"),
            ("vae_reconstructions.png", "VAE: held-out inputs (top 4 rows) and reconstructions (bottom 4)"),
            ("ddpm_trajectory.png", "DDPM denoising trajectory, every 50th of 1000 steps"),
            ("vae_samples.png", "VAE: 64 samples"), ("ddpm_samples.png", "DDPM: 64 samples (1000 steps)")]
    have = [(f, cap) for f, cap in figs if os.path.exists(os.path.join(ART, f))]
    for i in range(0, len(have), 2):
        cs = st.columns(2)
        for c_, (f, cap) in zip(cs, have[i:i + 2]):
            c_.image(os.path.join(ART, f), caption=cap, width="stretch")
    if not have:
        st.info("Training artifacts are not committed yet (run the training scripts).")

# ----------------------------------------------------------------------------- 6. Sample Audit
with tabs[5]:
    st.header("Sample Audit")
    st.markdown("Read straight from Supabase with the **anon key**. Row-level security allows SELECT only; "
                "only the API's service role can write. Rows hold a hash, parameters and a 16×16 thumbnail, never the image.")
    c = st.columns(3)
    fam = c[0].selectbox("Model", ["all", "vae", "ddpm"])
    lim = c[1].slider("Rows", 10, 200, 50)
    c[2].button("Refresh")
    try:
        params = {"select": "*", "order": "created_at.desc", "limit": str(lim)}
        if fam != "all":
            params["model_family"] = f"eq.{fam}"
        rows = sb_get("sample_audit", params)
    except ApiError as e:
        rows = []
        st.error(str(e))
    if rows:
        df = pd.DataFrame(rows)
        df["thumbnail"] = "data:image/jpeg;base64," + df["thumbnail_b64"].fillna("")
        df["params"] = df["denoising_steps_or_latent_summary"].apply(lambda d: json.dumps(d)[:80])
        show = df[["thumbnail", "created_at", "model_family", "kind", "generation_seed", "sample_hash", "params",
                   "signature_alg", "sample_id"]]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "thumbnail": st.column_config.ImageColumn("thumb", width="small"),
            "sample_hash": st.column_config.TextColumn("sha256", width="medium")})
        st.subheader("Drill into a sample's provenance")
        opts = {f"{r['created_at'][:19]} · {r['model_family']} · {r['sample_id'][:8]}": r["sample_id"] for r in rows}
        sel = st.selectbox("Sample", list(opts))
        sid = opts[sel]
        try:
            mrow = sb_get("provenance_manifests", {"sample_id": f"eq.{sid}", "select": "*"})
        except ApiError as e:
            mrow = []
            st.error(str(e))
        if mrow:
            man = mrow[0]["signed_manifest_json"]
            v = verify_manifest(man, trusted_key())
            c1, c2 = st.columns([1, 2])
            r = next(x for x in rows if x["sample_id"] == sid)
            if r.get("thumbnail_b64"):
                c1.image(big(png(r["thumbnail_b64"]), 160), caption="stored thumbnail (16×16)")
            c1.metric("Signature", "valid ✅" if v["signature"] else "INVALID ❌")
            c1.metric("Signed by trusted key", {True: "yes ✅", False: "NO ❌", None: "unknown"}[v["key_trusted"]])
            c1.caption(f"signed {mrow[0]['signed_at']} with {mrow[0]['signature_alg']}")
            check = c1.file_uploader("Have the PNG? Check it against this manifest", type=["png"], key="audit_up")
            if check:
                ok = hashlib.sha256(check.getvalue()).hexdigest() == man["assertions"]["c2pa.hash.data"]["hash"]
                c1.write("Image matches the signed hash ✅" if ok else "Image does NOT match ❌ (edited or different file)")
            c2.json(man)
        elif rows:
            st.warning("No manifest for this sample.")
    elif SB_URL:
        st.info("No samples yet. Generate some in the sampling tabs.")

# ----------------------------------------------------------------------------- 7. Provenance & model card
with tabs[6]:
    st.header("Provenance & Model Card")
    st.subheader("What each manifest contains")
    st.markdown("""
Every image returned by the API comes with a **C2PA-style claim** signed with **Ed25519**:

| Field | Meaning |
|---|---|
| `c2pa.hash.data` | SHA-256 of the exact PNG bytes returned to you (hard binding) |
| `c2pa.actions` | `c2pa.created` (or `c2pa.edited` for reconstructions) with IPTC `digitalSourceType = trainedAlgorithmicMedia` |
| `genstudio.model` | model family, run id, SHA-256 of the weights file, dataset |
| `genstudio.generation` | endpoint, seed, steps / latent summary (enough to regenerate the image) |
| `genstudio.disclosure` | synthetic = true, clinical_use = prohibited |
| `signature` | Ed25519 over the canonical JSON (sorted keys, no whitespace) plus the signer's public key |
""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**What it proves**
- The holder of GenStudio's private key signed *this* claim, and nothing in it changed since.
- The PNG you hold is byte-identical to the one the service produced, if its hash matches.
- Which model weights, seed and settings the service *says* it used. With the published weights you can rerun
  the seed and check you get the same hash.
""")
    with c2:
        st.markdown("""
**What it does not prove**
- That an image *without* a manifest is real. Manifests are opt-in and trivially stripped.
- Anything after a re-encode, crop or screenshot: the hash breaks, and nothing links the copy back.
- That the key is GenStudio's, unless you got the public key from a channel you trust (README, `/public_key` over HTTPS).
- That the model is safe, accurate, or medically meaningful.
""")
    st.markdown("**To verify as a stranger:** get the trusted public key out-of-band, check the Ed25519 signature over "
                "the canonical manifest, hash your PNG and compare with `c2pa.hash.data`, and optionally regenerate from "
                "the seed with the published weights. Python: `genstudio.provenance.verify_manifest(manifest, key, png_bytes)`.")
    if trusted_key():
        st.code(f"Ed25519 public key (base64): {trusted_key()}", language="text")
    st.divider()
    mc = os.path.join(ROOT, "docs", "MODEL_CARD.md")
    if os.path.exists(mc):
        st.markdown(open(mc, encoding="utf-8").read())
    try:
        st.subheader("Dataset card")
        st.json(api_get("/metrics", retries=1)["dataset_card"])
    except ApiError:
        pass

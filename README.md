# 🫁 GenStudio: VAE vs DDPM on Chest X-rays, with a Provenance Story

> **Synthetic images for education. Not real patients. Not for diagnosis or any clinical use.**
>
> Individual project by **Komal Khan** (sole author of all code, training, deployment, video and report).

| Deliverable | Link |
|---|---|
| GitHub | `https://github.com/<your-github-username>/genstudio` ← replace with your repository URL |
| Streamlit Cloud (UI) | [https://hksjmtbntf4qmdsisp2bfm.streamlit.app/](https://hksjmtbntf4qmdsisp2bfm.streamlit.app/) |
| Render.com (API) | [https://genstudio-api-cemf.onrender.com](https://genstudio-api-cemf.onrender.com) · [/docs](https://genstudio-api-cemf.onrender.com/docs) · [/version](https://genstudio-api-cemf.onrender.com/version) · [/healthz](https://genstudio-api-cemf.onrender.com/healthz) |
| Supabase project reference | `svedkwsfjijvezahxknb` (`https://svedkwsfjijvezahxknb.supabase.co`) |
| Signing public key (Ed25519, base64) | `LgCunl5uHS0QgRQCCWbhqVpyyhnmN++eBqOdwwr96J4=` (fingerprint `d9b02f6401b764bc…`, full value in §7) |
| Product presentation video (Komal Khan) | [Watch on Loom](https://www.loom.com/share/42169bd77ccc4d73b14c13d92bdce6a7) |
| Engineering report (Komal Khan) | [docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md) (template: [docs/ENGINEERING_REPORT_TEMPLATE.md](docs/ENGINEERING_REPORT_TEMPLATE.md)) |

### Status of claims in this README

Nothing below is marked done without evidence. Details and screenshots are in [docs/VERIFICATION.md](docs/VERIFICATION.md).

| Claim | Status | Evidence |
|---|---|---|
| Both models trained to convergence (Colab T4), fixed seeds | ✅ done | `artifacts/vae_elbo.png`, `artifacts/ddpm_loss.png`, `artifacts/*_run.json` |
| FID / IS with bootstrap CIs computed with torch-fidelity (n = 5,000) | ✅ done | `artifacts/metrics.json` |
| Runs persisted to Supabase `runs` | ✅ done (2026-12-19) | `training/persist_runs.py` wrote both runs; `/metrics` reads them |
| CI green on GitHub, incl. FID/IS reproducibility job | ⏳ pending | link the green run from the repository's Actions tab |
| Render API live, trained weights, database connected | ✅ done (2026-12-19) | [`/healthz`](https://genstudio-api-cemf.onrender.com/healthz) shows `db: up`; [`/version`](https://genstudio-api-cemf.onrender.com/version) shows the weights hashes and signing key |
| Streamlit app live, all 7 tabs working end to end | ✅ done (2026-12-19) | [https://hksjmtbntf4qmdsisp2bfm.streamlit.app/](https://hksjmtbntf4qmdsisp2bfm.streamlit.app/) |
| Sample Audit drills into a manifest and verifies it with the trusted key | ✅ done (2026-12-19) | Sample Audit and Provenance tabs in the live app |
| Live Supabase round-trip test passes | ⏳ pending | add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` as GitHub secrets, then link a CI run where it is not skipped |
| Sampling speed measured (GPU and 1-thread CPU) | ✅ done | `artifacts/sampling_speed_*.json` |
| Cold start handled (UI waits, then works) | ⏳ pending | screen recording or timed screenshot after 15+ min idle |
| Hosted FID/IS evaluator (`POST /evaluate`) | off on Render Free by design | see §2; can be enabled on a paid instance or locally |

### Documents

- [Model card](docs/MODEL_CARD.md) · dataset card (§3) · data persisted / not persisted (§5)
- Evaluation methodology and metric failure modes (§6) · provenance (§7) · ethics summary (§8)
- [Windows GPU training guide](docs/WINDOWS_GPU_TRAINING.md) · deployment (§11)
- [Rubric checklist](docs/RUBRIC_CHECKLIST.md) · [verification evidence](docs/VERIFICATION.md)
- [Engineering report](docs/ENGINEERING_REPORT.md) · [template](docs/ENGINEERING_REPORT_TEMPLATE.md)

---

## 1. Pitch

A research lab's science-communication team wants non-experts to *see* how two generative model families differ
and *understand* where their risks come from. GenStudio trains a **variational autoencoder** and a **denoising
diffusion probabilistic model** on the same data, lets anyone sample from both in the browser, scores them with
FID and Inception Score, and attaches a **signed, C2PA-style provenance manifest** to every image, logged in a
queryable Postgres audit trail.

**Why chest X-rays instead of MNIST, Fashion-MNIST or CelebA.** The brief lists those three datasets; with our
instructor's agreement we deliberately extended the brief to **PneumoniaMNIST** (MedMNIST v2, 28×28 pediatric
chest X-rays, CC BY 4.0) because medicine is where both the promise and the danger of synthetic images are most
concrete:

- *Everyday clinical direction, shown as an example only.* Hospitals and medical schools want synthetic X-rays
  for **teaching sets** (show students many normal vs. pneumonia patterns without exposing patient records),
  **data augmentation** for rare findings in research, and **privacy-preserving data sharing** between institutions.
  GenStudio demonstrates the mechanics at toy resolution; it is not a tool for any of these in practice.
- *Realistic harm.* A convincing fake scan can be inserted into a record, used for insurance fraud, or used to
  poison a training set. That makes the provenance requirement in the brief a real need, not a formality.
- *A better lesson about metrics.* Inception Score was designed for ImageNet-like photos. On X-rays it visibly
  fails, which is exactly the "understand how generative models are evaluated" goal (see §6).
- *It fits the three-cloud budget.* 28×28 grayscale keeps both models under 1.5 M parameters, so they run on
  Render's free CPU tier and train in under half an hour on a free Colab T4 GPU.

## 2. Architecture (three clouds, clean separation)

```
 Browser ──► Streamlit Cloud (ui/streamlit_app.py)
               │  HTTPS JSON (samples as base64 PNG)          │ HTTPS, anon key, SELECT only (RLS)
               ▼                                              ▼
           Render.com  FastAPI (api/main.py)  ──service-role──►  Supabase Postgres
           • VAE + DDPM (PyTorch CPU)          INSERT only      • runs
           • Ed25519 C2PA-style signer                          • samples (hash + ≤4 KB thumbnail)
           • FID/IS numbers from runs / artifacts               • provenance_manifests
                                                                • sample_audit (view)
 Colab T4 ─ training/*.py ─► weights/, artifacts/ (git) ─► runs (persist_runs.py)
```

| Endpoint | What it does |
|---|---|
| `POST /sample_vae` | `batch_size` 1–64, `seed`; or `latent` (decode one vector); or `latent` + `latent_b` + `interpolation_steps` (interpolation). Logs every image + signed manifest. |
| `POST /sample_ddpm` | `batch_size` 1–16, `steps` (respaced, capped by `MAX_DDPM_STEPS` on CPU), `seed`, `return_trajectory`, `trajectory_every` (K). Same logging. |
| `POST /reconstruct_vae` | multipart image upload → reconstruction. Logs **only the SHA-256 of the input**. |
| `GET /samples` | recent samples joined to `runs` and `provenance_manifests` |
| `GET /metrics` | FID, IS, CIs and dataset card from `runs` (falls back to committed `artifacts/metrics.json`) |
| `GET /provenance/{sample_id}` | signed manifest + server-side verification result |
| `GET /healthz`, `GET /version`, `GET /public_key` | liveness incl. DB status, weights hashes, limits, signing key |
| `POST /evaluate` | small-n (16–256) FID/IS with torch-fidelity against saved training-set statistics. Disabled unless `ENABLE_EVALUATION=1`, because Inception-v3 does not fit next to the models in Render Free's 512 MB. |

**Where the FID/IS evaluator lives.** The brief puts the evaluator behind FastAPI. The code is there (`POST /evaluate`,
reusing `training/evaluate.py`), but on the free instance it is switched off and `/metrics` serves the numbers
computed offline at n = 5,000. This is a deliberate trade-off, documented rather than hidden.

### Calling the API

```bash
API=https://genstudio-api-cemf.onrender.com
curl -s $API/version
curl -s -X POST $API/sample_vae  -H 'content-type: application/json' -d '{"batch_size": 4, "seed": 42}'
curl -s -X POST $API/sample_ddpm -H 'content-type: application/json' \
     -d '{"batch_size": 2, "steps": 50, "seed": 42, "return_trajectory": true, "trajectory_every": 5}'
curl -s -X POST $API/reconstruct_vae -F "file=@ui/examples/test_xray_0.png"
curl -s "$API/samples?limit=5"
curl -s $API/provenance/<sample_id>
```

PowerShell equivalent: `Invoke-RestMethod -Method Post -Uri "$API/sample_vae" -ContentType 'application/json' -Body '{"batch_size":4,"seed":42}'`.
Interactive docs with every schema: `$API/docs`.

### Error responses

| Status | When | What to do |
|---|---|---|
| 404 | `/provenance/{id}` for an unknown sample | check the id from `/samples` |
| 413 | upload over 5 MB on `/reconstruct_vae` | send a smaller image |
| 422 | out-of-range field (batch, steps, seed), wrong latent length, `latent_b` without `latent`, undecodable image | fix the field named in `detail` |
| 502 / 503 / 504 from Render | instance waking up (cold start) | wait; the UI retries automatically |
| 503 | Supabase unreachable on `/samples` or `/provenance`; `/evaluate` disabled or missing reference stats | sampling still works; check `/healthz` |

A DDPM request above the cap is **not** an error: it is served at the cap and the response says `"capped": true`.

**Robustness choices that the rubric's "Target" column asks for**
- **Render cold starts.** The free tier sleeps after 15 min. The UI polls `/healthz` for up to 90 s behind a status
  banner, and every API call retries on 502/503/504 or dropped connections with backoff and a 120 s timeout.
- **CPU step cap.** `MAX_DDPM_STEPS` (100 on Render, from the measured 1.27 s/image at 250 steps on one CPU thread) caps sampling. The schedule is *respaced* (Nichol &
  Dhariwal 2021) so 50 steps is still a correct sampler, just a coarser one. The UI slider reads the cap from `/version`.
- **Supabase outage.** A failed write never fails a request: images are still returned and signed with
  `logged: false`, rows go to a bounded retry queue flushed on the next successful write, and `/healthz` reports
  `db: down`. Tested in `test/test_supabase_outage.py`.
- **One inference at a time** (semaphore) to stay inside Render's 512 MB.

## 3. Dataset card

| | |
|---|---|
| Name | PneumoniaMNIST, MedMNIST v2 (Yang et al., *Scientific Data* 2023), CC BY 4.0 |
| Source | Kermany et al. 2018, pediatric (ages 1–5) chest X-rays, Guangzhou Women and Children's Medical Center |
| Size | 4,708 train · 524 val · 624 test, 28×28 grayscale, labels normal / pneumonia (~26% / 74% in train) |
| Use here | Unconditional generation; labels are not used. Train for fitting, val for VAE early stopping, train as FID reference, test held out for reconstructions and the real-vs-real baseline. |
| Limitations | One hospital, one age group; heavy class imbalance; 28×28 removes diagnostic detail. |
| Download | automatic via the `medmnist` package on first run (`./data`, git-ignored) |

## 4. Model card

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) (also rendered in the app's "Provenance & Model Card" tab).

## 5. Data persisted / not persisted

| Data | Persisted? | Where / form |
|---|---|---|
| Generated image (full 28×28 PNG) | **No** | returned to the caller as base64 only |
| SHA-256 of the full PNG | Yes | `samples.sample_hash`, and inside the signed manifest |
| Thumbnail | Yes | `samples.thumbnail_b64`: 16×16 lossy JPEG, ≤ 4 KB enforced by a Postgres `CHECK`. It cannot reproduce the hash, so it is not a copy of the image. |
| Seed, steps, latent summary (norm + first 4 dims) | Yes | `samples.generation_seed`, `samples.denoising_steps_or_latent_summary` |
| User-uploaded image for reconstruction | **No** | only `samples.input_sha256` |
| Reconstruction output | hash + thumbnail only | same rules as generated images |
| Signed manifest | Yes | `provenance_manifests.signed_manifest_json` |
| Signing private key | **Never** in DB or git | Render environment variable `SIGNING_PRIVATE_KEY_B64` |
| Service-role key | **Never** in UI or git | Render env var only. The UI holds the anon key, which RLS limits to SELECT. |
| Training data | Not stored by us | downloaded locally, git-ignored |

## 6. Evaluation methodology

- **FID** with `torch-fidelity` (`inception-v3-compat` pool3, 2048-d). 5,000 samples per model (DDPM at the full
  1,000 steps on GPU) against the 4,708-image training split. Grayscale is replicated to 3 channels; torch-fidelity
  resizes to 299×299.
- **Inception Score**, torch-fidelity, 10 splits.
- **95% bootstrap intervals**: Inception features are extracted once; generated features are resampled with replacement
  200 times (reference statistics fixed), percentile interval. They capture sampling noise of the generated set, not
  training-seed variance.
- **Baseline**: real test X-rays vs. real train X-rays. This is the realistic "perfect generator" floor for FID at this
  sample size, and the IS of real X-rays is the honest ceiling.
- **Reproduced in CI**: `training/check_repro.py` recomputes FID/IS on the committed weights (n = 1,000, 100 steps,
  fixed seed, CPU) on every push and fails if they drift more than 10% from `artifacts/ci_reference.json`.
- **Persisted** to `runs` by `training/persist_runs.py`; the Evaluation tab reads them via `/metrics`.
- **Qualitative**: side-by-side gallery with identical seeds, training curves, the denoising trajectory.

### Results

Trained on a Google Colab **Tesla T4** (PyTorch 2.14.1, CUDA 13.0), seed 42. Evaluated with n = 5,000 generated images
per model against the 4,708-image training split, DDPM at the full 1,000 steps. Source: `artifacts/metrics.json`,
`artifacts/*_run.json`, `artifacts/sampling_speed_*.json`.

| Model | FID ↓ [95% CI] | IS ↑ [95% CI] | Training | Sampling, T4 GPU (batch 8) | Sampling, 1 CPU thread |
|---|---|---|---|---|---|
| VAE | **162.33** [161.01, 163.66] | 2.162 [2.138, 2.186] | 13 s, early-stopped at epoch 26 of 60 | 0.09 ms / image | 0.77 ms / image |
| DDPM | **28.56** [27.29, 29.82] | 2.118 [2.090, 2.146] | 24.6 min, 40,000 iterations, final ε-MSE 0.022 | 31 ms (50 steps) · 154 ms (250) · 577 ms (1,000) | 277 ms (50 steps) · 1.27 s (250) |
| Real test X-rays vs train (baseline) | 23.67 | 2.587 | n/a | n/a | n/a |

CIs are the point estimate ± 1.96 × bootstrap standard error (200 resamples of the generated set). See "What the
bootstrap intervals do and do not cover" below for why this, not the raw percentile interval.

**What the numbers say.**
- **Sharpness / fidelity: DDPM by a wide margin.** Its FID (28.6) is close to the real-vs-real floor (23.7), while the
  VAE is about six times further away (162). The intervals are nowhere near overlapping. The galleries agree: DDPM
  samples show rib and clavicle structure; VAE samples and reconstructions are smooth, averaged chest silhouettes.
- **Speed: VAE by three to four orders of magnitude.** One decoder pass (0.09 ms on GPU) against one U-Net pass per
  step (577 ms at 1,000 steps), roughly 6,500× on the T4. On one CPU thread, 250 DDPM steps take 1.27 s per image,
  which is why the Render service caps sampling at 100 steps.
- **Stability: both trained smoothly, for different reasons.** The VAE's validation ELBO rose monotonically and
  plateaued; early stopping fired at epoch 26. Its KL term settled at only about 5–6 nats, a sign of partial posterior
  collapse: the decoder explains most of the image and the 16-d latent carries little, which is part of why samples are
  generic. The DDPM loss fell steadily (0.06 → 0.022) with no divergence; there is no adversarial game in either model.
- **IS contradicts FID, as expected.** The VAE has a slightly *higher* IS than the DDPM despite a far worse FID, and real
  X-rays score only 2.59 out of a possible 1,000. This is the failure mode described below, observed in our own data.

### Sampling-speed protocol

`training/benchmark_speed.py` times the generation call only (latent draw or denoising loop, plus the copy back to
CPU) after one untimed warm-up, over 3 trials of 8 images, and reports mean, SD and min ms per image. PNG encoding is
timed separately. Model loading, signing, database writes, HTTP and the browser are excluded, so the result is a lower
bound on what an app user waits. The CPU run uses **one thread** to approximate Render Free. DDPM is timed at several
step counts, which gives the speed side of the quality/speed trade-off. Compare models only on the same device and batch.

### What the bootstrap intervals do and do not cover

They resample the *generated images* with the reference statistics fixed. Resampling with replacement duplicates
images, which lowers apparent diversity and inflates every bootstrap FID: in our run the raw percentile interval for
the DDPM was [29.17, 31.70], entirely above the full-sample FID of 28.56. We therefore report the full-sample estimate
± 1.96 × bootstrap SE and keep the raw percentiles in `metrics.json` for transparency. They describe how much FID/IS would move with a
different draw of samples from the same trained model. They do not cover retraining with another seed, the choice of
reference set, or the ImageNet-to-X-ray domain mismatch, and FID's small-sample bias shifts the whole interval upward.
Two models whose intervals do not overlap differ by more than sampling noise; that is the only claim they support.

### Metric failure modes on this dataset
- **IS is close to meaningless for X-rays.** It rewards images that Inception-v3 confidently assigns to *one of 1,000
  ImageNet classes*, with diverse classes across the set. No X-ray is a confident ImageNet object, so real X-rays get a
  low IS too, and a generator can raise IS with artifacts that happen to trigger ImageNet features. We report it
  because the brief asks for it and treat it as a cautionary example.
- **FID uses ImageNet features.** It measures distance in a feature space built for natural photos, upsampled from
  28 px. It is sensitive to global texture and blur (so it clearly punishes VAE blur) but blind to clinically
  important detail. Two models can have equal FID and different medical plausibility.
- **Small reference set bias.** FID is biased upward at small n; with 4,708 references the absolute number is not
  comparable to published CIFAR/ImageNet FIDs, only across our models at the same n. Hence the real-vs-real baseline.
- **Memorisation scores well.** A DDPM that copies training X-rays gets an excellent FID. FID cannot tell generalisation
  from memorisation; a nearest-neighbour check against the training set is the minimum safeguard.
- **Class imbalance is invisible.** An unconditional model that only produces pneumonia-like images can still score
  well because the reference is 74% pneumonia.

## 7. Provenance: what the manifest proves and does not prove

**Trusted signing key for this deployment** (get it from here or `https://genstudio-api-cemf.onrender.com/public_key`, and compare):

- Ed25519 public key (base64): `LgCunl5uHS0QgRQCCWbhqVpyyhnmN++eBqOdwwr96J4=`
- Fingerprint (SHA-256 of the raw key): `d9b02f6401b764bc405b40a1e95ae389b9ea83b2df4a2915a9326f49a0268789`

Each image gets a detached, C2PA-*style* claim (structure of C2PA: `claim_generator`, `c2pa.actions` with IPTC
`digitalSourceType: trainedAlgorithmicMedia`, `c2pa.hash.data`, plus `genstudio.model`, `genstudio.generation`,
`genstudio.disclosure`), canonicalised as sorted-key compact JSON and signed with **Ed25519**. It is not a conformant
C2PA manifest store: there is no JUMBF box inside the PNG and no X.509 certificate chain to a trust list.

**It proves**: the holder of GenStudio's private key signed this exact claim; nobody altered a field since (one changed
byte breaks the signature, see `test/test_manifest_schema.py`); a PNG whose SHA-256 matches is byte-identical to what the
service emitted; and the service *asserts* which weights (by hash), seed and settings produced it. Because sampling is
seeded per image, anyone with the published weights can regenerate the image and check the hash, which turns the
assertion into something checkable.

**It does not prove**: that an unsigned image is real (absence of a manifest proves nothing); anything about an image
that was re-encoded, resized, cropped or screenshotted (the hash breaks, and the detached manifest cannot be found from
the pixels); that the key belongs to us, unless the verifier obtained the public key from a trusted channel (this README,
`/public_key` over HTTPS); that timestamps are honest (no trusted timestamp authority); or that the image is medically
meaningful, safe, or free of memorised patient data.

**How a downstream consumer verifies**: (1) get the public key out-of-band; (2) fetch the manifest by `sample_id`
(`GET /provenance/{id}` or Supabase); (3) verify the Ed25519 signature over the canonical JSON without the `signature`
field; (4) SHA-256 the PNG and compare with `c2pa.hash.data`; (5) optionally re-run the seed with the weights whose hash
is in the manifest. `genstudio.provenance.verify_manifest(manifest, public_key, png_bytes)` does steps 3 and 4, and the
Sample Audit tab does them in the browser.

### Signing key handling

- `python -m genstudio.keygen` prints a fresh Ed25519 private key (base64) and its public key. The private key goes
  only into Render's environment as `SIGNING_PRIVATE_KEY_B64`; it is never written to disk by the app, the database or git.
- If the variable is missing the API still runs but signs with a throwaway key and says so (`ephemeral: true` in
  `/version` and `ephemeral_signing_key: true` inside every manifest). Those manifests stop verifying against the
  published key after a restart, so a deployment with an ephemeral key does not count as done.
- Every manifest and `provenance_manifests` row carries the key's SHA-256 fingerprint. To rotate: generate a new key,
  replace the Render variable, and **keep every old public key** in the table below so older manifests stay verifiable.

| Fingerprint (SHA-256 of raw public key) | Public key (base64) | In use from | Retired |
|---|---|---|---|
| `d9b02f6401b764bc405b40a1e95ae389b9ea83b2df4a2915a9326f49a0268789` | `LgCunl5uHS0QgRQCCWbhqVpyyhnmN++eBqOdwwr96J4=` | 2026-12-19 | still active |

### Checking the database setup by hand

After running the migration, run these in the Supabase SQL editor; each should give the stated result.

```sql
-- RLS is on for all three tables (expect three rows, all true)
select relname, relrowsecurity from pg_class where relname in ('runs','samples','provenance_manifests');

-- the 4 KB thumbnail cap is enforced by Postgres itself (expect: violates check constraint)
insert into samples (run_id, sample_hash, thumbnail_b64)
values ((select id from runs limit 1), repeat('a',64), repeat('x',5000));
```

And from a terminal with the **anon** key, a write must be refused (expect HTTP 401 or 403, "row-level security"):

```bash
curl -s -X POST "$SUPABASE_URL/rest/v1/runs" -H "apikey: $ANON" -H "Authorization: Bearer $ANON" \
     -H 'content-type: application/json' -d '{"model_family":"vae","run_name":"should-fail"}'
```

## 8. Ethics, watermarking, governance (summary; full text in the engineering report)

- **Named harm: fabricated medical scans.** Scaled to full resolution, the same pipeline could make convincing chest
  X-rays used for insurance or disability fraud, fake research data, inserting false findings into a patient record,
  or poisoning datasets used to train diagnostic AI.
- **Technical mitigations and their limits.** C2PA manifests let honest pipelines label synthetic images, and let PACS
  viewers flag them, but they are opt-in and strippable. Invisible watermarks (e.g. SynthID-style, or a key-seeded
  pattern in the DDPM's initial noise) survive some re-encoding but can be removed by an adversary, and at 28×28 there is
  almost no capacity to hide one. Neither can prove that an unlabelled image is real; they only help the honest case.
- **Governance mitigations.** Disclosure in the manifest and UI (`clinical_use: prohibited`), no raw image storage,
  signing key held only by the service, published model and dataset cards, rate-limited public API, and an explicit
  prohibited-use list. At scale: institutional review before release, access-controlled weights, and hospital
  procurement rules that require provenance on any synthetic image entering clinical systems.
- **Worldview reflection.** The engineering report responds to Ephesians 4:25 ("having put away falsehood, let each one
  of you speak the truth with his neighbor"): the manifest is a way of telling the truth about where an image came from,
  and its limits show why truthfulness has to be practised by people and institutions, not only enforced by cryptography.

## 9. Repository layout

```
genstudio/            shared package: models/vae.py, models/ddpm.py, provenance.py, imaging.py, data.py, registry.py
api/                  FastAPI app (main.py), Supabase/PostgREST store with outage queue (store.py), requirements.txt
ui/                   Streamlit app (streamlit_app.py), requirements.txt, .streamlit/
training/             train_vae.py, train_ddpm.py (resumable), evaluate.py, benchmark_speed.py, persist_runs.py, check_repro.py
notebooks/            train_colab.ipynb: the whole training pipeline on a free Colab T4
supabase/migrations/  SQL migration: runs, samples, provenance_manifests, sample_audit view, RLS
test/                 pytest: VAE shape, DDPM determinism, manifest schema, Supabase round-trip, Supabase outage
weights/ artifacts/   trained weights, metrics.json, figures (committed after training)
docs/                 model card, Windows GPU guide, engineering report template
.github/workflows/    CI: tests on every push + FID/IS reproducibility job
render.yaml           Render blueprint
```

## 10. Run it

**Train** (Colab: `notebooks/train_colab.ipynb`; local GPU: `.\scripts\train_all.ps1`): see [docs/WINDOWS_GPU_TRAINING.md](docs/WINDOWS_GPU_TRAINING.md). RTX 3070 Laptop: VAE ~1–3 min,
DDPM ~15–30 min (40k iterations, AMP), evaluation ~10 min, CI reference ~20 min on CPU.

**Or on Google Colab:** open `notebooks/train_colab.ipynb` in Colab, pick a T4 GPU, Run all. It trains, evaluates,
benchmarks and downloads `genstudio_results.zip` (weights, artifacts, example X-rays) to unzip into the repo.

**Locally**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or your CUDA wheel
pip install -r requirements-dev.txt
pytest                                  # works before training too (untrained fallback weights)
uvicorn api.main:app --reload           # http://localhost:8000/docs  (in-memory store without Supabase env vars)
API_URL=http://localhost:8000 streamlit run ui/streamlit_app.py
```

## 11. Deploy

1. **Supabase**: create a project → SQL editor → run `supabase/migrations/20261218000000_genstudio_init.sql`
   (or `supabase db push`). Copy the project URL, `anon` key and `service_role` key. The migration ends with
   `grant usage on schema public to anon, authenticated, service_role;` and `grant all on all tables in schema public to service_role;`.
   Some new projects do not grant these by default, and without them `/healthz` reports `db: down`. On a project
   created before this fix, run those two lines once in the SQL editor.
2. **Keys**: `python -m genstudio.keygen`. Private key → Render only. Public key → this README and Streamlit secrets.
3. **Render**: New → Blueprint → this repo (uses `render.yaml`). Set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`,
   `SIGNING_PRIVATE_KEY_B64`. Check `/healthz` shows `"db": "up"` and `/version` shows `"trained": true` and `"ephemeral": false`.
4. **Persist runs**: `python -m training.persist_runs` with the service-role key in your shell. Each run's `id` is
   derived from its `run_name` (`genstudio.run_id_for`), the same id the API uses for `samples.run_id`. If runs were
   saved with an older version that used random ids, sample inserts fail on the foreign key (HTTP 500); fix it once with
   `update runs set id = '3da4bf3c-83c1-5879-be83-c31383203e0b' where run_name = 'vae-pneumonia28-seed42';` and
   `update runs set id = '874635fe-0a16-5245-8c60-4b3b5a19f5f1' where run_name = 'ddpm-pneumonia28-seed42';`.
5. **Streamlit Cloud**: New app → this repo → main file `ui/streamlit_app.py`. Secrets: `API_URL`, `SUPABASE_URL`,
   `SUPABASE_ANON_KEY`, `TRUSTED_PUBLIC_KEY` (see `ui/.streamlit/secrets.toml.example`).
6. **GitHub**: add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` as repository secrets to enable the live round-trip test in CI
   (use a separate test project if you prefer to keep CI rows out of the demo audit trail).

## 12. Tests

| Required test | File |
|---|---|
| Shape test on `/sample_vae` | `test/test_sample_vae_shape.py` (also interpolation endpoints, validation, input-hash-only logging) |
| Determinism on `/sample_ddpm` under a fixed seed | `test/test_sample_ddpm_determinism.py` (also single-sample regeneration from its manifest seed, CPU step cap) |
| Schema test on the provenance manifest | `test/test_manifest_schema.py` (also tamper detection, untrusted key) |
| Supabase round trip: retrieve by `sample_id` and verify | `test/test_supabase_roundtrip.py` (PostgREST fake offline; live project when secrets are set) |
| Supabase outage | `test/test_supabase_outage.py` (sampling still works, queue flushes after recovery) |
| Run ids agree | `test/test_run_ids.py` (API and `persist_runs.py` use the same `runs.id`) |
| Hosted evaluator | `test/test_hosted_evaluator.py` (off by default; computes FID/IS when enabled) |

## 13. Individual contribution

This is an individual project: **Komal Khan** completed every task below alone.

**Key points**
- Chose and justified chest X-rays (PneumoniaMNIST) as an extension of the brief, with the instructor's agreement.
- Designed the Supabase schema with row-level security, a 4 KB thumbnail constraint and an audit view.
- Implemented the VAE and the DDPM in PyTorch and trained them with fixed seeds on Google Colab (T4), after diagnosing slow data loading on a local RTX 3070 Ti Laptop GPU.
- Evaluated both with torch-fidelity FID/IS, bootstrap intervals and a real-data baseline; CI re-checks the numbers.
- Built the FastAPI service with Ed25519-signed C2PA-style manifests and graceful Supabase-outage handling.
- Built the 7-tab Streamlit app with Render cold-start handling and a Sample Audit drill-down.
- Wrote the pytest suite and GitHub Actions CI, deployed all three clouds, and wrote the documentation, video and report.

**Full task list (all owned by Komal Khan)**
1. Fork template, choose dataset, write pitch
2. SQL migration and Supabase setup (RLS, view, thumbnail constraint)
3. VAE implementation, training, ELBO plot, samples, reconstructions, persist run
4. DDPM implementation, training, ≥32 samples, denoising trajectory, persist run
5. FID/IS evaluation with torch-fidelity, bootstrap CIs, comparison table, CI reproducibility
6. (Optional) GAN with a named stabilisation technique: `<done / not attempted>`
7. FastAPI backend: 8 endpoints, logging, C2PA-style signing, outage handling
8. Streamlit frontend: 7 tabs, cold-start handling, Sample Audit drill-down
9. Pytest suite and GitHub Actions CI
10. Deployment to Render, Streamlit Cloud, Supabase
11. README, model card, dataset card, data policy
12. Video walkthrough and engineering report

**Evidence:** commit history `<link to commits>` · video [Loom](https://www.loom.com/share/42169bd77ccc4d73b14c13d92bdce6a7) · report [docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md)

## AI assistance disclosure

The code scaffold and documentation drafts were produced with help from Claude (Anthropic), an AI assistant, and then
reviewed, run, trained, deployed and edited by Komal Khan. The engineering report's analysis and reflections are the
author's own words, and all reported numbers come from the author's own runs.

## References
Kingma & Welling 2014 (VAE) · Ho, Jain & Abbeel 2020 (DDPM) · Rogge & Rasul, *The Annotated Diffusion Model* (Hugging
Face) · Nichol & Dhariwal 2021 (respacing) · Heusel et al. 2017 (FID) · Salimans et al. 2016 (IS) · Obukhov et al.,
torch-fidelity · Yang et al. 2023 (MedMNIST v2) · Kermany et al. 2018 · C2PA Technical Specification 2.x · IPTC Digital
Source Type vocabulary.

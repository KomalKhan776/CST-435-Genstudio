# Verification evidence

Record what was actually checked, when, and how. Leave a line as "not yet verified" rather than guessing.
Put screenshots in `docs/assets/` and link them here.

## Training (Google Colab)

| Item | Value | Date | Evidence |
|---|---|---|---|
| GPU, PyTorch version | Tesla T4 · 2.14.1+cu130 | 2026-12-19 | `artifacts/sampling_speed_cuda.json` |
| VAE epochs run, best val loss, training time | 26 (early stop), 503.68 nats, 13 s | 2026-12-19 | `artifacts/vae_run.json`, `artifacts/vae_elbo.png` |
| DDPM iterations, final loss, training time | 40,000, 0.0221, 1,478 s | 2026-12-19 | `artifacts/ddpm_run.json`, `artifacts/ddpm_loss.png` |
| Weights SHA-256 (VAE, DDPM) | `f72839d1…`, `68cda4e3…` (full values in `artifacts/*_run.json`) | 2026-12-19 | must equal `/version` on Render |

## Evaluation

| Item | Value | Evidence |
|---|---|---|
| VAE FID [95% CI], IS [95% CI], n | 162.33 [161.01, 163.66], 2.162 [2.138, 2.186], 5,000 | `artifacts/metrics.json` |
| DDPM FID [95% CI], IS [95% CI], n, steps | 28.56 [27.29, 29.82], 2.118 [2.090, 2.146], 5,000, 1,000 | `artifacts/metrics.json` |
| Real test vs train baseline FID, IS | 23.67, 2.587 | `artifacts/metrics.json` |
| CI reproducibility job result | | Actions run link |
| Sampling speed, ms/image (GPU; CPU 1 thread) | VAE 0.09; 0.77 · DDPM 50 steps 31; 277 · DDPM 250 steps 154; 1,270 | `artifacts/sampling_speed_cuda.json`, `artifacts/sampling_speed_cpu.json` |

## Local checks done before deployment (2026-12-19)

- 25 pytest tests pass with the trained weights (1 skipped: live Supabase, needs credentials).
- API served the trained weights locally; `/version` hashes match `artifacts/*_run.json`; 100-step DDPM batch of 8 took 2.7 s on a 4-core CPU.
- All Streamlit tabs ran without exceptions against the local API; Sample Audit, against a stand-in for Supabase, showed signature valid and trusted key yes.

## Deployment

| Check | Expected | Result | Date |
|---|---|---|---|
| Render `/healthz` | `status ok`, `db up` | ✅ db up | 2026-12-19 |
| Render `/version` | `trained: true` for both, `ephemeral: false`, fingerprint matches README | not yet verified | |
| Streamlit: each of the 7 tabs renders and works | no errors | ✅ all 7 work | 2026-12-19 |
| Cold start: open the app after 15+ min idle | banner waits, then sampling works | not yet verified | |
| Sample Audit: select an old sample, signature valid, trusted key yes | ✅ ✅ | ✅ works | 2026-12-19 |
| Sample Audit: upload the downloaded PNG of that sample | "Image matches the signed hash" | not yet verified | |
| Supabase: anon key write refused | 401/403 | not yet verified | |
| Supabase: 5,000-char thumbnail insert refused | check constraint error | not yet verified | |
| Live round-trip test in CI (secrets set) | passed, not skipped | not yet verified | |

## Deployment issues found and fixed (2026-12-19)

- **Every tab returned HTTP 500.** `persist_runs.py` had saved runs with random ids, while the API logs samples
  against ids derived from the run name, so every sample insert failed the `samples.run_id` foreign key. Fixed in the
  database by updating the two run ids, and in the code: `persist_runs.py` now uses `genstudio.run_id_for`
  (`test/test_run_ids.py`).
- **`/healthz` reported `db: down`.** The new Supabase project had not granted schema usage to the API roles. Fixed with
  two `grant` statements, now part of the migration.

Live URLs: API https://genstudio-api-cemf.onrender.com · app https://hksjmtbntf4qmdsisp2bfm.streamlit.app/ · Supabase `svedkwsfjijvezahxknb`.

## Known limits (state them, do not hide them)

- Hosted `POST /evaluate` is disabled on Render Free (memory); `/metrics` serves the offline numbers.
- Manifests are detached and C2PA-style, not embedded, and not chained to a certificate authority.
- Determinism is guaranteed on the same hardware and PyTorch build; a different CPU or GPU can change pixel values
  slightly and therefore the hash.

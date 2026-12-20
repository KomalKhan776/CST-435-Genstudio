# Rubric checklist (AIT-204 Topic 7, "Target" column)

Tick each line only when its evidence exists. Paths are in this repo unless noted.

| Rubric criterion | What "Target" asks | Where it is met | Done |
|---|---|---|---|
| ELBO derivation and DDPM forward/reverse | ELBO from the variational principle; KL motivated as latent regulariser; forward/reverse derived; simple MSE explained intuitively | Streamlit "Concepts" tab (`ui/streamlit_app.py`, tab 1): Jensen bound, exact gap as KL to the true posterior, closed-form KL, reparameterisation; forward kernel, closed-form q(x_t\|x_0), posterior q(x_{t-1}\|x_t,x_0), ε-parameterisation, L_simple, plain-language analogy | ☐ |
| VAE and DDPM training and sample quality | converged, seeded, runs persisted, galleries in the app, clean side-by-side in Evaluation | `training/train_vae.py` (early stop on val ELBO), `training/train_ddpm.py` (EMA), `seed_everything`, per-sample seeds; `persist_runs.py`; Evaluation tab gallery with identical seeds; ≥32 samples via batch slider | ☐ |
| Generative-model evaluation | torch-fidelity FID/IS, reproduced in CI, persisted to runs, README discusses failure modes | `training/evaluate.py`, bootstrap CIs, real-vs-real baseline; `.github/workflows/ci.yml` job `metrics-reproducibility`; `runs.fid*` columns; README §6 "Metric failure modes" | ☐ |
| Provenance manifest and C2PA reasoning | signed C2PA-style manifest persisted, surfaced in the app, substantive does/does-not-prove discussion | `genstudio/provenance.py` (Ed25519), `provenance_manifests` table, Sample Audit and Provenance tabs, README §7 | ☐ |
| Three-cloud deployment and Sample Audit | all three clouds, clean separation, hashes plus tiny thumbnails only, audit drills into any past manifest | `render.yaml`, Streamlit Cloud, Supabase migration (4 KB CHECK, RLS); Sample Audit tab reads Supabase with the anon key and verifies any selected manifest | ☐ |
| Code execution and functionality | all required pytest tests pass, incl. DDPM determinism | `test/` (shape, determinism, schema, round trip, plus outage, evaluator, meta); CI on every push | ☐ |
| Participation and contribution | strong ownership and follow-through | README §13 individual statement and task list, commit history | ☐ |
| Professional documentation | pitch, three URLs, model card, dataset card, evaluation methodology, hashed-vs-thumbnail policy | README top table, §1, §3, §4 and `docs/MODEL_CARD.md`, §5, §6 | ☐ |
| Ethical consideration | named harm, technical mitigations with limits, governance mitigations, Christian-worldview reflection on stewardship | README §8 summary; full text in the engineering report (Ephesians 4:25 section) | ☐ |

Extras the rubric's Target column implies and this repo covers: CI on every push, a Supabase outage test
(`test/test_supabase_outage.py`), Render cold-start handling (UI health polling and retries), and a DDPM step cap
for CPU inference (`MAX_DDPM_STEPS`, `test_steps_are_capped_for_cpu`).

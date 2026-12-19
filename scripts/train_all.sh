#!/usr/bin/env bash
# Same pipeline for Linux/macOS/Colab.
set -euo pipefail
python -m training.train_vae  --epochs 60
python -m training.train_ddpm --iters 40000 --amp
python -m training.evaluate   --n 5000 --ddpm-steps 1000 --bootstrap 200
python -m training.benchmark_speed --device cuda --steps 50,250,1000
python -m training.benchmark_speed --device cpu --steps 10,50,250
python -m training.check_repro --write-reference
python -m pytest
if [[ -n "${SUPABASE_URL:-}" && -n "${SUPABASE_SERVICE_ROLE_KEY:-}" ]]; then python -m training.persist_runs; fi

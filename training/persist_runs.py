"""Upsert the trained runs (with their FID/IS) into Supabase `runs`.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python -m training.persist_runs
"""
from __future__ import annotations

import json
import os
import sys

import httpx

from genstudio import run_id_for


def main():
    url, key = os.environ["SUPABASE_URL"].rstrip("/"), os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    metrics = json.load(open("artifacts/metrics.json")) if os.path.exists("artifacts/metrics.json") else {"models": {}}
    rows = []
    for fam in ("vae", "ddpm", "gan"):
        p = f"artifacts/{fam}_run.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        mm = metrics["models"].get(fam, {})
        rows.append({
            "id": run_id_for(r["run_name"]),  # same id the API uses for samples.run_id
            "model_family": fam, "run_name": r["run_name"], "dataset": "PneumoniaMNIST-28",
            "hyperparameters": r["hyperparameters"], "training_duration": r["training_duration"],
            "final_loss": r.get("final_loss"), "seed": r.get("seed"), "weights_sha256": r["weights_sha256"],
            "device": r.get("device"),
            "fid": mm.get("fid"), "fid_ci_low": (mm.get("fid_ci") or [None, None])[0],
            "fid_ci_high": (mm.get("fid_ci") or [None, None])[1],
            "inception_score": mm.get("is_mean"), "inception_score_std": mm.get("is_std"),
            "is_ci_low": (mm.get("is_ci") or [None, None])[0], "is_ci_high": (mm.get("is_ci") or [None, None])[1],
            "notes": json.dumps({"eval_n": mm.get("n"), "ddpm_steps": mm.get("ddpm_steps"),
                                 "baseline_real_test_vs_train": metrics.get("baseline_real_test_vs_train")}),
        })
    if not rows:
        sys.exit("no artifacts/*_run.json found; train first")
    resp = httpx.post(f"{url}/rest/v1/runs?on_conflict=run_name", json=rows, timeout=30, headers={
        "apikey": key, "Authorization": f"Bearer {key}",
        "Prefer": "resolution=merge-duplicates,return=representation"})
    resp.raise_for_status()
    for r in resp.json():
        print(r["model_family"], r["id"], "FID", r["fid"], "IS", r["inception_score"])


if __name__ == "__main__":
    main()

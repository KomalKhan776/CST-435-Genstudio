"""CI check: recompute FID/IS with torch-fidelity on the committed weights and
compare with the committed reference (artifacts/ci_reference.json).

Small n keeps CI on CPU around 20-30 minutes (most of it is Inception on the 4,708 reference images); the headline numbers in the README use
n=5000 at 1000 steps. The reference is produced by running exactly this script
once locally with --write-reference.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

CMD = [sys.executable, "-m", "training.evaluate", "--n", "1000", "--ddpm-steps", "100",
       "--bootstrap", "0", "--seed", "2024", "--out", "artifacts/metrics_ci.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-reference", action="store_true")
    ap.add_argument("--rel-tol", type=float, default=0.10)  # reference may come from a GPU run
    ap.add_argument("--allow-gpu", action="store_true",
                    help="write the reference on GPU (much faster; CI on CPU then differs by sampling noise, usually <5%%)")
    a = ap.parse_args()
    if not (os.path.exists("weights/vae.pt") and os.path.exists("weights/ddpm.pt")):
        print("no committed weights yet; skipping reproducibility check")
        return
    # Always on CPU, so a reference written on a laptop GPU machine matches the CPU-only CI runner.
    env = dict(os.environ) if a.allow_gpu else {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run(CMD, check=True, env=env)
    got = json.load(open("artifacts/metrics_ci.json"))["models"]
    if a.write_reference or not os.path.exists("artifacts/ci_reference.json"):
        json.dump(got, open("artifacts/ci_reference.json", "w"), indent=1)
        print("wrote artifacts/ci_reference.json")
        return
    ref = json.load(open("artifacts/ci_reference.json"))
    bad = []
    for fam, r in ref.items():
        for k in ("fid", "is_mean"):
            g, e = got[fam][k], r[k]
            ok = abs(g - e) <= a.rel_tol * abs(e)
            print(f"{fam:5s} {k:8s} reference {e:9.3f}  CI {g:9.3f}  {'ok' if ok else 'MISMATCH'}")
            if not ok:
                bad.append((fam, k))
    if bad:
        sys.exit(f"metrics not reproduced within {a.rel_tol:.0%}: {bad}")


if __name__ == "__main__":
    main()

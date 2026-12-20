"""persist_runs.py and the API must use the same runs.id, or sample inserts break the foreign key."""
import json

from genstudio import run_id_for


def test_api_run_ids_match_persist_runs(client):
    v = client.get("/version").json()
    from genstudio.registry import ARTIFACTS_DIR
    import os
    for fam in ("vae", "ddpm"):
        p = os.path.join(ARTIFACTS_DIR, f"{fam}_run.json")
        if os.path.exists(p):
            assert v["models"][fam]["run_id"] == run_id_for(json.load(open(p))["run_name"])

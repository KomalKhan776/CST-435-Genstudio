"""POST /evaluate: disabled by default (Render free tier memory), works when enabled."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.store import MemoryStore


def test_evaluate_disabled_by_default(client):
    r = client.post("/evaluate", json={"model": "vae", "n": 16})
    assert r.status_code == 503
    assert client.get("/version").json()["hosted_evaluation"] is False


def test_evaluate_enabled(models, signer, tmp_path, monkeypatch):
    pytest.importorskip("torch_fidelity")
    import api.main as main_mod

    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, 2048)).astype(np.float32)
    np.savez_compressed(tmp_path / "fid_ref_stats.npz", mu=a.mean(0), sigma=np.cov(a, rowvar=False).astype(np.float32), n=64)
    monkeypatch.setenv("ENABLE_EVALUATION", "1")
    monkeypatch.setattr(main_mod, "ARTIFACTS_DIR", str(tmp_path))
    c = TestClient(create_app(store=MemoryStore(), models=models, signer=signer))
    r = c.post("/evaluate", json={"model": "ddpm", "n": 16, "steps": 3, "seed": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fid"] > 0 and body["inception_score_mean"] >= 1.0
    assert body["ddpm_steps"] == 3

"""Shape test on /sample_vae."""
import base64
import hashlib
import io

import pytest
from PIL import Image


@pytest.mark.parametrize("n", [1, 8, 32])
def test_sample_vae_returns_batch_of_28x28_pngs(client, n):
    r = client.post("/sample_vae", json={"batch_size": n, "seed": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == n and len(body["samples"]) == n
    for s in body["samples"]:
        png = base64.b64decode(s["image_png_b64"])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        im = Image.open(io.BytesIO(png))
        assert im.size == (28, 28) and im.mode == "L"
        assert hashlib.sha256(png).hexdigest() == s["sample_hash"]
        assert len(s["latent"]) == 16


def test_sample_vae_interpolation_shape(client):
    a = client.post("/sample_vae", json={"batch_size": 2, "seed": 1}).json()["samples"]
    r = client.post("/sample_vae", json={"latent": a[0]["latent"], "latent_b": a[1]["latent"],
                                         "interpolation_steps": 6})
    assert r.status_code == 200
    s = r.json()["samples"]
    assert len(s) == 6
    # endpoints of the interpolation reproduce the two original samples exactly
    assert s[0]["sample_hash"] == a[0]["sample_hash"]
    assert s[-1]["sample_hash"] == a[1]["sample_hash"]


def test_sample_vae_rejects_bad_inputs(client):
    assert client.post("/sample_vae", json={"batch_size": 0}).status_code == 422
    assert client.post("/sample_vae", json={"batch_size": 65}).status_code == 422
    assert client.post("/sample_vae", json={"latent": [0.0] * 3}).status_code == 422
    assert client.post("/sample_vae", json={"latent_b": [0.0] * 16}).status_code == 422


def test_reconstruct_logs_only_input_hash(client, store):
    buf = io.BytesIO()
    Image.new("L", (64, 64), 128).save(buf, format="PNG")
    data = buf.getvalue()
    r = client.post("/reconstruct_vae", files={"file": ("x.png", data, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["input_sha256"] == hashlib.sha256(data).hexdigest()
    row = store.samples[body["sample_id"]]
    assert row["input_sha256"] == body["input_sha256"]
    assert row["kind"] == "reconstruction"
    # nothing derived from the raw upload except its hash is persisted
    assert body["input_png_b64"] not in str(row)

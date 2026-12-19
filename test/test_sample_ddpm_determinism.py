"""Determinism test on /sample_ddpm under a fixed seed, plus the CPU step cap."""


def _hashes(client, **kw):
    r = client.post("/sample_ddpm", json={"batch_size": 3, "steps": 10, **kw})
    assert r.status_code == 200
    return [s["sample_hash"] for s in r.json()["samples"]], r.json()


def test_same_seed_same_images(client):
    h1, _ = _hashes(client, seed=1234)
    h2, _ = _hashes(client, seed=1234)
    assert h1 == h2


def test_different_seed_different_images(client):
    h1, _ = _hashes(client, seed=1)
    h2, _ = _hashes(client, seed=100)  # per-sample seeds are base+i, so keep them apart
    assert set(h1).isdisjoint(h2)


def test_single_sample_reproducible_from_its_manifest_seed(client):
    """Each sample has its own RNG stream, so sample i of a batch can be regenerated alone."""
    hs, body = _hashes(client, seed=500)
    s1 = body["samples"][1]
    seed = s1["manifest"]["assertions"]["genstudio.generation"]["seed"]
    again, _ = _hashes(client, seed=seed)
    assert again[0] == s1["sample_hash"]


def test_steps_are_capped_for_cpu(client):
    r = client.post("/sample_ddpm", json={"batch_size": 1, "steps": 1000, "seed": 0}).json()
    assert r["capped"] is True
    assert r["steps_used"] <= r["max_steps"] == 20
    assert r["samples"][0]["parameters"]["denoising_steps"] == r["steps_used"]


def test_trajectory_frames(client):
    r = client.post("/sample_ddpm", json={"batch_size": 1, "steps": 10, "seed": 3,
                                          "return_trajectory": True, "trajectory_every": 2}).json()
    frames = r["trajectory"]["frames_png_b64"]
    assert len(frames) >= 5
    assert r["trajectory"]["every_k"] == 2

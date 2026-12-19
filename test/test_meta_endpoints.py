def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ok"


def test_version(client):
    v = client.get("/version").json()
    assert set(v["models"]) == {"vae", "ddpm"}
    assert v["signing"]["alg"] == "Ed25519"
    assert v["limits"]["max_ddpm_steps"] == 20


def test_metrics_has_dataset_card(client):
    m = client.get("/metrics").json()
    assert "PneumoniaMNIST" in m["dataset_card"]["name"]
    assert {r["model_family"] for r in m["runs"]} >= {"vae", "ddpm"}


def test_samples_and_provenance(client):
    s = client.post("/sample_vae", json={"batch_size": 2, "seed": 3}).json()["samples"]
    got = client.get("/samples?limit=5").json()["samples"]
    assert {g["id"] for g in got} >= {x["sample_id"] for x in s}
    p = client.get(f"/provenance/{s[0]['sample_id']}").json()
    assert p["verification"]["valid"] is True
    assert client.get("/provenance/00000000-0000-0000-0000-000000000000").status_code == 404

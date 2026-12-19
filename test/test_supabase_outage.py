"""A Supabase outage must degrade the audit trail, not the product."""
import httpx
from fastapi.testclient import TestClient

from api.main import create_app
from api.store import SupabaseStore


def _down(request):
    raise httpx.ConnectError("connection refused", request=request)


class Flaky:
    def __init__(self):
        self.up = False
        self.posts = []

    def __call__(self, request):
        if not self.up:
            raise httpx.ConnectTimeout("timeout", request=request)
        if request.method == "POST":
            self.posts.append(request.url.path)
            return httpx.Response(201)
        return httpx.Response(200, json=[{"id": "x"}] if "runs" in request.url.path else [])


def test_sampling_still_works_when_supabase_is_down(models, signer):
    store = SupabaseStore("https://down.supabase.co", "k", client=httpx.Client(transport=httpx.MockTransport(_down)))
    c = TestClient(create_app(store=store, models=models, signer=signer))
    r = c.post("/sample_vae", json={"batch_size": 4, "seed": 1})
    assert r.status_code == 200
    assert all(s["logged"] is False for s in r.json()["samples"])
    assert all("manifest" in s for s in r.json()["samples"])  # still signed, still returned
    h = c.get("/healthz").json()
    assert h["status"] == "ok" and h["db"] == "down" and h["pending_writes"] == 4
    assert c.get("/samples").status_code == 503
    assert c.get("/metrics").status_code == 200  # falls back to committed artifacts


def test_pending_writes_flush_after_recovery(models, signer):
    t = Flaky()
    store = SupabaseStore("https://flaky.supabase.co", "k", client=httpx.Client(transport=httpx.MockTransport(t)))
    c = TestClient(create_app(store=store, models=models, signer=signer))
    c.post("/sample_ddpm", json={"batch_size": 2, "steps": 3, "seed": 5})
    assert len(store.pending) == 2
    t.up = True
    assert c.post("/admin/flush").json() == {"flushed": 2, "pending": 0}
    assert t.posts.count("/rest/v1/samples") == 2
    assert t.posts.count("/rest/v1/provenance_manifests") == 2

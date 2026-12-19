"""Supabase round trip: a sample's manifest can be fetched by sample_id and verified.

Runs offline against an in-memory PostgREST fake (same HTTP calls as production),
and against the real Supabase project when SUPABASE_URL and
SUPABASE_SERVICE_ROLE_KEY are set (CI sets them from repository secrets).
"""
import base64
import json
import os
import re
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.store import SupabaseStore
from genstudio.provenance import verify_manifest


class FakePostgrest:
    """Just enough of PostgREST for the calls SupabaseStore makes."""

    def __init__(self):
        self.tables = {"runs": [], "samples": [], "provenance_manifests": []}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        table = request.url.path.rsplit("/", 1)[-1]
        rows = self.tables[table]
        if request.method == "POST":
            new = json.loads(request.content)
            new = new if isinstance(new, list) else [new]
            for r in new:
                r.setdefault("id", str(uuid.uuid4()))
                r.setdefault("created_at", "2026-01-01T00:00:00+00:00")
                if table == "provenance_manifests" and any(x["sample_id"] == r["sample_id"] for x in rows):
                    return httpx.Response(409, json={"message": "duplicate"})
                rows.append(r)
            return httpx.Response(201, json=new if "representation" in request.headers.get("prefer", "") else None)
        out = rows
        for k, v in request.url.params.items():
            if v.startswith("eq."):
                out = [r for r in out if str(r.get(k)) == v[3:]]
        if table == "samples" and "runs(" in request.url.params.get("select", ""):
            out = [{**s, "runs": next((r for r in self.tables["runs"] if r["id"] == s["run_id"]), None),
                    "provenance_manifests": [p for p in self.tables["provenance_manifests"]
                                             if p["sample_id"] == s["id"]]} for s in out]
        return httpx.Response(200, json=out)


def _roundtrip(client, signer_pk):
    s = client.post("/sample_ddpm", json={"batch_size": 1, "steps": 5, "seed": 77}).json()["samples"][0]
    assert s["logged"] is True
    r = client.get(f"/provenance/{s['sample_id']}")
    assert r.status_code == 200
    body = r.json()
    png = base64.b64decode(s["image_png_b64"])
    v = verify_manifest(body["manifest"], trusted_public_key_b64=signer_pk, image_bytes=png)
    assert v["valid"], v
    assert body["manifest"]["assertions"]["c2pa.hash.data"]["hash"] == s["sample_hash"]
    audit = client.get("/samples?limit=20").json()["samples"]
    assert any(a["id"] == s["sample_id"] for a in audit)
    row = next(a for a in audit if a["id"] == s["sample_id"])
    assert re.fullmatch(r"[0-9a-f]{64}", row["sample_hash"].strip())
    assert len(row["thumbnail_b64"]) <= 4096
    assert "image_png_b64" not in row          # raw bytes never stored


def test_roundtrip_via_postgrest_fake(models, signer):
    fake = FakePostgrest()
    store = SupabaseStore("https://fake.supabase.co", "service-key",
                          client=httpx.Client(transport=httpx.MockTransport(fake)))
    client = TestClient(create_app(store=store, models=models, signer=signer))
    _roundtrip(client, signer.public_key_b64)
    assert len(fake.tables["runs"]) == 1  # run row created once, lazily


@pytest.mark.skipif(not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY")),
                    reason="live Supabase credentials not configured")
def test_roundtrip_live_supabase(models, signer):
    store = SupabaseStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"], timeout=15)
    client = TestClient(create_app(store=store, models=models, signer=signer))
    _roundtrip(client, signer.public_key_b64)

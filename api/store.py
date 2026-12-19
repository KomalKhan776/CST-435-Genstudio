"""Persistence layer. SupabaseStore talks to PostgREST with the service-role key;
MemoryStore is a drop-in used by tests and as the local dev default.

Outage policy: a failed write never fails a user request. The sample is still
returned, marked `logged: false`, and the row is kept in a bounded in-process
retry queue that is flushed on the next successful write (or via POST /admin/flush).
"""
from __future__ import annotations

import collections
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

import httpx


class StoreUnavailable(RuntimeError):
    pass


class MemoryStore:
    name = "memory"

    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.samples: dict[str, dict] = {}
        self.manifests: dict[str, dict] = {}
        self.pending: collections.deque = collections.deque(maxlen=500)

    def healthy(self) -> bool:
        return True

    def ensure_run(self, row: dict) -> dict:
        for r in self.runs.values():
            if r["run_name"] == row["run_name"]:
                return r
        r = {"id": str(uuid.uuid4()), "created_at": _now(), **row}
        self.runs[r["id"]] = r
        return r

    def list_runs(self) -> list[dict]:
        return sorted(self.runs.values(), key=lambda r: r["created_at"])

    def insert_sample_with_manifest(self, sample: dict, manifest: dict) -> None:
        self.samples[sample["id"]] = {"created_at": _now(), **sample}
        self.manifests[manifest["sample_id"]] = {"id": str(uuid.uuid4()), **manifest}

    def recent_samples(self, limit: int = 50) -> list[dict]:
        rows = sorted(self.samples.values(), key=lambda s: s["created_at"], reverse=True)[:limit]
        out = []
        for s in rows:
            r = self.runs.get(s["run_id"], {})
            p = self.manifests.get(s["id"], {})
            out.append({**s, "runs": {k: r.get(k) for k in ("model_family", "run_name", "fid", "inception_score")},
                        "provenance_manifests": [{k: p.get(k) for k in ("id", "signature_alg", "signed_at")}] if p else []})
        return out

    def get_manifest(self, sample_id: str) -> Optional[dict]:
        return self.manifests.get(sample_id)

    def flush(self) -> int:
        return 0


class SupabaseStore:
    name = "supabase"

    def __init__(self, url: str, service_key: str, timeout: float = 5.0, client: Optional[httpx.Client] = None):
        self.base = url.rstrip("/") + "/rest/v1"
        self.h = {"apikey": service_key, "Authorization": f"Bearer {service_key}", "Content-Type": "application/json"}
        self.c = client or httpx.Client(timeout=timeout)
        self.pending: collections.deque = collections.deque(maxlen=500)
        self._lock = threading.Lock()

    def _req(self, method: str, path: str, **kw):
        try:
            r = self.c.request(method, f"{self.base}/{path}", headers={**self.h, **kw.pop("headers", {})}, **kw)
        except httpx.HTTPError as e:
            raise StoreUnavailable(f"supabase unreachable: {e.__class__.__name__}") from e
        if r.status_code >= 500 or r.status_code in (401, 403, 404, 408, 429):
            raise StoreUnavailable(f"supabase {r.status_code}: {r.text[:200]}")
        r.raise_for_status()
        return r.json() if r.content else None

    def healthy(self) -> bool:
        try:
            self._req("GET", "runs?select=id&limit=1")
            return True
        except Exception:
            return False

    def ensure_run(self, row: dict) -> dict:
        got = self._req("GET", "runs", params={"run_name": f"eq.{row['run_name']}", "select": "*"})
        if got:
            return got[0]
        return self._req("POST", "runs?on_conflict=run_name", json=row,
                         headers={"Prefer": "resolution=merge-duplicates,return=representation"})[0]

    def list_runs(self) -> list[dict]:
        return self._req("GET", "runs", params={"select": "*", "order": "created_at.asc"})

    def insert_sample_with_manifest(self, sample: dict, manifest: dict) -> None:
        with self._lock:
            self._flush_locked()
            self._req("POST", "samples", json=sample, headers={"Prefer": "return=minimal"})
            self._req("POST", "provenance_manifests", json=manifest, headers={"Prefer": "return=minimal"})

    def _flush_locked(self) -> int:
        n = 0
        while self.pending:
            s, m = self.pending[0]
            self._req("POST", "samples?on_conflict=id", json=s,
                      headers={"Prefer": "resolution=ignore-duplicates,return=minimal"})
            self._req("POST", "provenance_manifests?on_conflict=sample_id", json=m,
                      headers={"Prefer": "resolution=ignore-duplicates,return=minimal"})
            self.pending.popleft(); n += 1
        return n

    def flush(self) -> int:
        with self._lock:
            return self._flush_locked()

    def recent_samples(self, limit: int = 50) -> list[dict]:
        return self._req("GET", "samples", params={
            "select": "*,runs(model_family,run_name,fid,inception_score),provenance_manifests(id,signature_alg,signed_at)",
            "order": "created_at.desc", "limit": str(limit)})

    def get_manifest(self, sample_id: str) -> Optional[dict]:
        got = self._req("GET", "provenance_manifests", params={"sample_id": f"eq.{sample_id}", "select": "*"})
        return got[0] if got else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

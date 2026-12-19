"""C2PA-style provenance manifests signed with Ed25519.

This is *C2PA-style*, not a conformant C2PA manifest store: there is no JUMBF box
embedded in the PNG and no X.509 certificate chain. It mirrors the C2PA claim
structure (claim_generator, assertions incl. c2pa.actions and c2pa.hash.data,
digitalSourceType) so the same reasoning applies, and it is detached: it lives in
Postgres and is bound to the image only by the SHA-256 hash.

Canonical form: JSON with sorted keys and no whitespace, UTF-8. The signature
covers the canonical bytes of the manifest with the "signature" field removed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

SIGNATURE_ALG = "Ed25519"
MANIFEST_VERSION = "genstudio.manifest/1"
TRAINED_ALGORITHMIC_MEDIA = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"

MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["manifest_version", "claim_generator", "title", "format", "instance_id",
                 "created_at", "assertions", "signature"],
    "properties": {
        "manifest_version": {"const": MANIFEST_VERSION},
        "claim_generator": {"type": "string"},
        "title": {"type": "string"},
        "format": {"const": "image/png"},
        "instance_id": {"type": "string", "pattern": "^xmp:iid:[0-9a-f-]{36}$"},
        "created_at": {"type": "string", "format": "date-time"},
        "assertions": {
            "type": "object",
            "required": ["c2pa.actions", "c2pa.hash.data", "genstudio.generation", "genstudio.model"],
            "properties": {
                "c2pa.actions": {
                    "type": "object", "required": ["actions"],
                    "properties": {"actions": {"type": "array", "minItems": 1, "items": {
                        "type": "object", "required": ["action", "digitalSourceType"],
                        "properties": {"action": {"enum": ["c2pa.created", "c2pa.edited"]},
                                       "digitalSourceType": {"const": TRAINED_ALGORITHMIC_MEDIA}}}}},
                },
                "c2pa.hash.data": {
                    "type": "object", "required": ["alg", "hash"],
                    "properties": {"alg": {"const": "sha256"}, "hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
                },
                "genstudio.generation": {
                    "type": "object", "required": ["endpoint", "seed", "parameters"],
                },
                "genstudio.model": {
                    "type": "object", "required": ["model_family", "run_id", "weights_sha256", "dataset"],
                    "properties": {"model_family": {"enum": ["vae", "ddpm", "gan"]}},
                },
                "genstudio.disclosure": {"type": "object"},
            },
        },
        "signature": {
            "type": "object", "required": ["alg", "public_key", "public_key_fingerprint", "value"],
            "properties": {"alg": {"const": SIGNATURE_ALG}, "value": {"type": "string"},
                           "public_key": {"type": "string"},
                           "public_key_fingerprint": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
        },
    },
}


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class Signer:
    def __init__(self, private_key: Ed25519PrivateKey, ephemeral: bool = False):
        self._sk = private_key
        self.ephemeral = ephemeral
        raw = self._sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.public_key_b64 = base64.b64encode(raw).decode()
        self.fingerprint = hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_env(cls, var: str = "SIGNING_PRIVATE_KEY_B64") -> "Signer":
        """Load a raw 32-byte Ed25519 private key (base64) from the environment.
        Falls back to an ephemeral key, which is flagged in /version and every manifest."""
        val = os.getenv(var)
        if val:
            return cls(Ed25519PrivateKey.from_private_bytes(base64.b64decode(val)))
        return cls(Ed25519PrivateKey.generate(), ephemeral=True)

    @staticmethod
    def generate_b64() -> str:
        sk = Ed25519PrivateKey.generate()
        raw = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                               serialization.NoEncryption())
        return base64.b64encode(raw).decode()

    def build_and_sign(
        self,
        *,
        instance_id: str,
        sample_hash: str,
        model_family: str,
        run_id: str,
        weights_sha256: str,
        endpoint: str,
        seed: Optional[int],
        parameters: dict,
        claim_generator: str,
        action: str = "c2pa.created",
        input_sha256: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> dict:
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "claim_generator": claim_generator,
            "title": f"{model_family}-{instance_id[-12:]}.png",
            "format": "image/png",
            "instance_id": f"xmp:iid:{instance_id}",
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "assertions": {
                "c2pa.actions": {"actions": [{
                    "action": action,
                    "digitalSourceType": TRAINED_ALGORITHMIC_MEDIA,
                    "softwareAgent": claim_generator,
                }]},
                "c2pa.hash.data": {"alg": "sha256", "hash": sample_hash},
                "genstudio.generation": {
                    "endpoint": endpoint, "seed": seed, "parameters": parameters,
                    **({"input_sha256": input_sha256} if input_sha256 else {}),
                },
                "genstudio.model": {
                    "model_family": model_family, "run_id": run_id,
                    "weights_sha256": weights_sha256, "dataset": "PneumoniaMNIST-28",
                },
                "genstudio.disclosure": {
                    "synthetic": True,
                    "clinical_use": "prohibited",
                    "statement": "Synthetic image produced by a generative model for education. "
                                 "Not a real patient. Not for diagnosis, training clinical models, or clinical decisions.",
                    "ephemeral_signing_key": self.ephemeral,
                },
            },
        }
        sig = self._sk.sign(canonical(manifest))
        manifest["signature"] = {
            "alg": SIGNATURE_ALG,
            "public_key": self.public_key_b64,
            "public_key_fingerprint": self.fingerprint,
            "value": base64.b64encode(sig).decode(),
        }
        return manifest


def verify_manifest(manifest: dict, trusted_public_key_b64: Optional[str] = None,
                    image_bytes: Optional[bytes] = None) -> dict:
    """Verify a manifest. Returns a dict of individual checks plus `valid`.

    * signature: the Ed25519 signature matches the canonical body.
    * key_trusted: the embedded key equals the key the verifier trusts (obtained
      out-of-band, e.g. GET /public_key or the README). Without this check, anyone
      could re-sign a forged manifest with their own key.
    * hash_matches: only if image bytes are provided, sha256(image) == c2pa.hash.data.
    """
    out = {"signature": False, "key_trusted": None, "hash_matches": None}
    try:
        sig = manifest["signature"]
        body = {k: v for k, v in manifest.items() if k != "signature"}
        pk = Ed25519PublicKey.from_public_bytes(base64.b64decode(sig["public_key"]))
        pk.verify(base64.b64decode(sig["value"]), canonical(body))
        out["signature"] = True
    except (InvalidSignature, KeyError, ValueError, TypeError):
        out["signature"] = False
    if trusted_public_key_b64 is not None:
        out["key_trusted"] = manifest.get("signature", {}).get("public_key") == trusted_public_key_b64
    if image_bytes is not None:
        out["hash_matches"] = hashlib.sha256(image_bytes).hexdigest() == \
            manifest.get("assertions", {}).get("c2pa.hash.data", {}).get("hash")
    out["valid"] = out["signature"] and out["key_trusted"] is not False and out["hash_matches"] is not False
    return out


def validate_schema(manifest: dict) -> None:
    import jsonschema

    jsonschema.validate(manifest, MANIFEST_SCHEMA)

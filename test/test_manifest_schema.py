"""Schema test on the provenance manifest, and tamper detection."""
import base64
import copy

import jsonschema
import pytest

from genstudio.provenance import MANIFEST_SCHEMA, TRAINED_ALGORITHMIC_MEDIA, validate_schema, verify_manifest


@pytest.fixture()
def manifest(client):
    return client.post("/sample_ddpm", json={"batch_size": 1, "steps": 5, "seed": 11}).json()["samples"][0]


def test_manifest_matches_schema(manifest):
    validate_schema(manifest["manifest"])
    m = manifest["manifest"]
    assert m["assertions"]["c2pa.hash.data"]["hash"] == manifest["sample_hash"]
    assert m["assertions"]["c2pa.actions"]["actions"][0]["digitalSourceType"] == TRAINED_ALGORITHMIC_MEDIA
    assert m["assertions"]["genstudio.disclosure"]["clinical_use"] == "prohibited"
    assert m["instance_id"].endswith(manifest["sample_id"])


def test_schema_rejects_missing_hash(manifest):
    bad = copy.deepcopy(manifest["manifest"])
    del bad["assertions"]["c2pa.hash.data"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, MANIFEST_SCHEMA)


def test_signature_verifies_and_binds_image(manifest, signer):
    png = base64.b64decode(manifest["image_png_b64"])
    v = verify_manifest(manifest["manifest"], trusted_public_key_b64=signer.public_key_b64, image_bytes=png)
    assert v == {"signature": True, "key_trusted": True, "hash_matches": True, "valid": True}


def test_tampering_is_detected(manifest, signer):
    m = copy.deepcopy(manifest["manifest"])
    m["assertions"]["genstudio.generation"]["seed"] = 999
    assert verify_manifest(m)["signature"] is False
    # a different image does not match the hash binding
    v = verify_manifest(manifest["manifest"], signer.public_key_b64, image_bytes=b"not the image")
    assert v["hash_matches"] is False and v["valid"] is False


def test_untrusted_key_is_flagged(manifest):
    from genstudio.provenance import Signer
    other = Signer.from_env("NO_SUCH_VAR")
    v = verify_manifest(manifest["manifest"], trusted_public_key_b64=other.public_key_b64)
    assert v["signature"] is True and v["key_trusted"] is False and v["valid"] is False

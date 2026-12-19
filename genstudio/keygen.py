"""Print a new Ed25519 signing key for Render, and its public key for the README.

    python -m genstudio.keygen
"""
import base64

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .provenance import Signer

if __name__ == "__main__":
    sk_b64 = Signer.generate_b64()
    s = Signer(Ed25519PrivateKey.from_private_bytes(base64.b64decode(sk_b64)))
    print("SIGNING_PRIVATE_KEY_B64 =", sk_b64, "   <- Render env var only. Never commit.")
    print("public key (base64)     =", s.public_key_b64, "   <- put in README and Streamlit TRUSTED_PUBLIC_KEY")
    print("fingerprint (sha256)    =", s.fingerprint)

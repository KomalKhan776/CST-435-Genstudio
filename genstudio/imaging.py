"""Image encoding helpers. The full-resolution PNG is hashed and returned to the
client; only a small lossy thumbnail is ever persisted."""
from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
import torch
from PIL import Image

THUMB_SIZE = 16          # 16x16 lossy JPEG, cannot reproduce the full-resolution hash
THUMB_MAX_B64 = 4096     # enforced again by a CHECK constraint in Postgres


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """(1,H,W) or (H,W) float in [0,1] -> 8-bit grayscale PIL image."""
    arr = img.detach().cpu().squeeze().clamp(0, 1).numpy()
    return Image.fromarray((arr * 255).round().astype(np.uint8), mode="L")


def png_bytes(img: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    # fixed options so encoding is byte-for-byte deterministic
    tensor_to_pil(img).save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def thumbnail_b64(img: torch.Tensor) -> str:
    pil = tensor_to_pil(img).resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)
    for q in (75, 60, 40, 20):
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q)
        s = b64(buf.getvalue())
        if len(s) <= THUMB_MAX_B64:
            return s
    raise ValueError("thumbnail exceeds 4 KB")


def decode_upload(data: bytes, size: int = 28) -> torch.Tensor:
    """Any uploaded image -> (1,1,size,size) float tensor in [0,1]."""
    pil = Image.open(io.BytesIO(data)).convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, None]


def grid_png(imgs: torch.Tensor, nrow: int = 8) -> bytes:
    from torchvision.utils import make_grid

    g = make_grid(imgs, nrow=nrow, padding=1, pad_value=1.0)
    return png_bytes(g[0:1])

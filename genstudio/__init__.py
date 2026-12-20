"""GenStudio: VAE vs DDPM on PneumoniaMNIST chest X-rays, with signed provenance."""
__version__ = "1.0.0"
IMG_SIZE = 28
CHANNELS = 1
DATASET_NAME = "PneumoniaMNIST-28"

import uuid as _uuid

# Run ids are derived from the run name, so training/persist_runs.py and the API agree on
# the same id without having to look it up (samples.run_id is a foreign key to runs.id).
RUN_NS = _uuid.UUID("6f1c3a52-7d1e-4b8e-9a43-1d1b5c0e9a77")


def run_id_for(run_name: str) -> str:
    return str(_uuid.uuid5(RUN_NS, run_name))

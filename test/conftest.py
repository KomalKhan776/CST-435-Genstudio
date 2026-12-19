import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("GENSTUDIO_NO_AUTOAPP", "1")
os.environ.setdefault("MAX_DDPM_STEPS", "20")   # keep CI fast; the cap itself is tested

from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from api.store import MemoryStore  # noqa: E402
from genstudio.provenance import Signer  # noqa: E402
from genstudio.registry import load_models  # noqa: E402


@pytest.fixture(scope="session")
def models():
    return load_models()


@pytest.fixture(scope="session")
def signer():
    return Signer.from_env()


@pytest.fixture()
def store():
    return MemoryStore()


@pytest.fixture()
def client(models, signer, store):
    return TestClient(create_app(store=store, models=models, signer=signer))

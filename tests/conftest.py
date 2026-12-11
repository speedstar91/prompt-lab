import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_ollama  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def server():
    srv, url = fake_ollama.start()
    import os
    os.environ["OLLAMA_HOST"] = url
    yield url
    srv.shutdown()

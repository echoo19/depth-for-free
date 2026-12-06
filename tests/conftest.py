import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lab.common  # noqa: E402,F401  (pins HF caches inside the repo)


@pytest.fixture(scope="session")
def gpu():
    """Session-wide GPU mutex. Any test that touches CUDA must request this fixture."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    with lab.common.gpu_lock():
        yield torch.device("cuda")

"""Queue launcher for the extras job `new_arch` (see lab/extras/jobs.py for what it does).

    python scripts/extras/new_arch.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lab.common  # noqa: E402,F401  (first: pins HF caches)
from lab.extras.jobs import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["new_arch"] + sys.argv[1:]))

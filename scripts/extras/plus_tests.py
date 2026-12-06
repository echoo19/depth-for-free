"""CPU job (no GPU, no model): rescore saved completions on HumanEval+ / MBPP+.

    python scripts/extras/plus_tests.py [--only A_seed0] [--scan-extras] [--workers 8] [--force]

Resumable per run / suite / mode; re-run it whenever more runs have finished. See
lab/extras/plus_tests.py. Output: results/extras/plus_tests/<run>/plus_<suite>_<mode>.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lab.common  # noqa: E402,F401  (first: pins HF caches)
from lab.extras.plus_tests import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

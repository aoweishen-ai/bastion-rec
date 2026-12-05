"""End-to-end check on synthetic data (about half a minute on a laptop CPU).

Equivalent to:
    bastion-bench benchmark --preset smoke --seeds 2021 2022 --output runs/smoke \
        --max-requests 60 --calibration-requests 60 --sasrec-epochs 5 --retention 20
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bastion.cli import main  # noqa: E402

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    output = sys.argv[1] if len(sys.argv) > 1 else "runs/smoke"
    sys.exit(main(["benchmark", "--preset", "smoke", "--seeds", "2021", "2022",
                   "--output", output, "--max-requests", "60", "--calibration-requests", "60",
                   "--sasrec-epochs", "5", "--retention", "20", "--quiet"]))

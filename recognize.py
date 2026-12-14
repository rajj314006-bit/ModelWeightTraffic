"""Replay a controlled service policy, then estimate its behavior.

Example: python recognize.py --fixture BCDA --events 512
The consistency check requires a stronger paired original-answer bank.
Use --theta with a local Theta snapshot for a fresh, expensive query encode.
Default mode uses an exact digest lookup and never downloads any weights.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from catalog import CONTROLS, POLICIES, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=int, default=512)
    p.add_argument("--fixture", choices=POLICIES + CONTROLS, default="BCDA")
    p.add_argument(
        "--budget",
        type=int,
        default=0,
        help="Maximum total paired contradictions allowed per candidate",
    )
    p.add_argument("--trial", type=int, default=0, help="Order offset")
    p.add_argument("--theta", type=Path, help="Preverified local Theta-3B release")
    p.add_argument("--memory", action="store_true")
    a = p.parse_args()
    if not 1 <= a.events <= 512 or a.trial < 0 or a.budget < 0:
        p.error("use 1–512 events and nonnegative offsets and budgets")
    print(
        json.dumps(
            run(
                kind=a.fixture,
                n=a.events,
                https=not a.memory,
                budget=a.budget,
                theta_path=a.theta,
                trial=a.trial,
            ),
            indent=2,
        )
    )

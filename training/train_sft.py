"""Legacy command retained as a pointer to the Cyran scratch trainer."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_tier import main as train_tier_main
from env_compat import get_env


def main() -> None:
    os.environ.setdefault("CYRAN_TIER", get_env("CYRAN_TIER", "4.0"))
    os.environ.setdefault("CYRAN_DATASET", get_env("CYRAN_DATASET", str(ROOT / "training/data/renamed/cyran_4_0.jsonl")))
    os.environ.setdefault("CYRAN_OUTPUT", get_env("CYRAN_OUTPUT", str(ROOT / "training/output/novyrix-tier-4.0-scratch")))
    train_tier_main()


if __name__ == "__main__":
    main()

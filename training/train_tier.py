"""Compatibility entry point for training one Cyran tier from scratch."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_research_cache import export_cache_examples
from env_compat import get_env
from scratch_lm import main as scratch_main


def main() -> None:
    tier = get_env("CYRAN_TIER", "4.0")
    export_cache_examples()
    dataset_paths = [
        Path(item).expanduser()
        for item in get_env("CYRAN_DATASET", "").split(os.pathsep)
        if item.strip()
    ]
    if not dataset_paths:
        raise FileNotFoundError("CYRAN_DATASET must name at least one JSONL or text corpus")
    cached_examples = ROOT / "training" / "data" / "cached_research" / f"cyran_{tier.replace('.', '_')}.jsonl"
    if cached_examples.is_file() and cached_examples.stat().st_size:
        dataset_paths.append(cached_examples)
    output = Path(get_env("CYRAN_OUTPUT", ""))
    for dataset in dataset_paths:
        if not dataset.is_file():
            raise FileNotFoundError(f"Training dataset not found: {dataset}")
    if not output:
        raise ValueError("CYRAN_OUTPUT must name a scratch checkpoint directory")

    sys.argv = [
        "scratch_lm.py",
        "--corpus", *(str(dataset) for dataset in dataset_paths),
        "--output-dir", str(output),
        *(["--source-manifest", *[
            str(Path(item).expanduser())
            for item in get_env("CYRAN_DATA_SOURCES").split(os.pathsep)
            if item.strip()
        ]] if get_env("CYRAN_DATA_SOURCES") else []),
        "--steps", get_env("CYRAN_TRAIN_STEPS", "1000"),
        "--eval-every", get_env("CYRAN_EVAL_EVERY", "100"),
        "--eval-batches", get_env("CYRAN_EVAL_BATCHES", "20"),
        "--batch-size", get_env("CYRAN_BATCH_SIZE", "8"),
        "--context-length", get_env("CYRAN_CONTEXT_LENGTH", "256"),
        "--width", get_env("CYRAN_MODEL_WIDTH", "256"),
        "--layers", get_env("CYRAN_MODEL_LAYERS", "4"),
        "--heads", get_env("CYRAN_MODEL_HEADS", "4"),
        "--learning-rate", get_env("CYRAN_LR", "3e-4"),
        "--weight-decay", get_env("CYRAN_WEIGHT_DECAY", "0.1"),
        "--warmup-steps", get_env("CYRAN_WARMUP_STEPS", "100"),
        "--min-lr-ratio", get_env("CYRAN_MIN_LR_RATIO", "0.1"),
        "--validation-fraction", get_env("CYRAN_VALIDATION_FRACTION", "0.15"),
        "--gradient-accumulation-steps", get_env("CYRAN_GRAD_ACCUM", "1"),
        "--early-stopping-patience", get_env("CYRAN_EARLY_STOP_PATIENCE", "12"),
        "--min-delta", get_env("CYRAN_MIN_DELTA", "0.001"),
        "--seed", get_env("CYRAN_SEED", "42"),
    ]
    print(f"Training Cyran {tier} from random initialization; no pretrained model is used.")
    scratch_main()


if __name__ == "__main__":
    main()

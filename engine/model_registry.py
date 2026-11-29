import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_FILE = ROOT / "models" / "registry.json"

# Keep the original directories so existing weights and in-progress training
# runs continue to resolve without copying, renaming, or rewriting checkpoints.
SCRATCH_CHECKPOINTS = {
    "cyran-4.0": ROOT / "training" / "output" / "novyrix-tier-4.0-scratch",
    "cyran-5.0": ROOT / "training" / "output" / "novyrix-tier-5.0-scratch",
    "cyran-6.0": ROOT / "training" / "output" / "novyrix-tier-6.0-scratch",
}

LEGACY_CHECKPOINTS = {
    "cyran-4.0": ROOT / "training" / "output" / "novyrix-3.2-scratch",
    "cyran-5.0": ROOT / "training" / "output" / "novyrix-4.0-scratch",
    "cyran-6.0": ROOT / "training" / "output" / "novyrix-5.7-scratch",
}

LEGACY_CHECKPOINT_ENVS = {
    "cyran-4.0": ("NOVYRIX_MODEL_4_0_CHECKPOINT", "NOVYRIX_3_2_CHECKPOINT"),
    "cyran-5.0": ("NOVYRIX_MODEL_5_0_CHECKPOINT", "NOVYRIX_4_0_CHECKPOINT"),
    "cyran-6.0": ("NOVYRIX_MODEL_6_0_CHECKPOINT", "NOVYRIX_5_7_CHECKPOINT"),
}

MODEL_ALIASES = {
    "novyrix-3.2": "cyran-4.0",
    "novyrix-4.0": "cyran-4.0",
    "novyrix-5.0": "cyran-5.0",
    "novyrix-5.7": "cyran-6.0",
    "novyrix-6.0": "cyran-6.0",
}


def normalize_model_id(model_id):
    """Return canonical Cyran IDs while accepting pre-rebrand model IDs."""
    value = (model_id or "").strip().lower()
    if value in MODEL_ALIASES:
        return MODEL_ALIASES[value]
    if value.startswith("cyran-"):
        return value
    return value


def _models_from_registry():
    if REGISTRY_FILE.exists():
        data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        return data.get("models", [])
    return [
        {"id": "cyran-4.0", "display_name": "Cyran 4.0", "tier": "low", "max_new_tokens": 512, "temperature": 0.6, "checkpoint_env": "CYRAN_MODEL_4_0_CHECKPOINT"},
        {"id": "cyran-5.0", "display_name": "Cyran 5.0", "tier": "medium", "max_new_tokens": 1024, "temperature": 0.65, "checkpoint_env": "CYRAN_MODEL_5_0_CHECKPOINT"},
        {"id": "cyran-6.0", "display_name": "Cyran 6.0", "tier": "high", "max_new_tokens": 1536, "temperature": 0.65, "checkpoint_env": "CYRAN_MODEL_6_0_CHECKPOINT"},
    ]


def get_models():
    return _models_from_registry()


def get_model(model_id):
    canonical = normalize_model_id(model_id)
    return next((model for model in get_models() if model["id"] == canonical), None)


def get_checkpoint(model_id):
    model = get_model(model_id)
    if model is None:
        raise ValueError(f"Unknown Cyran model: {model_id}")

    env_names = (model.get("checkpoint_env", ""), *LEGACY_CHECKPOINT_ENVS[model["id"]])
    configured = next((os.getenv(name, "").strip() for name in env_names if name and os.getenv(name, "").strip()), "")
    checkpoint = Path(configured).expanduser() if configured else SCRATCH_CHECKPOINTS[model["id"]]
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    checkpoint = checkpoint.resolve()

    if not configured and not checkpoint.exists():
        old_checkpoint = LEGACY_CHECKPOINTS[model["id"]].resolve()
        if old_checkpoint.exists():
            checkpoint = old_checkpoint

    if not checkpoint.exists():
        return str(checkpoint)
    if not checkpoint.is_dir() and checkpoint.suffix != ".pt":
        raise ValueError(f"Cyran loads scratch checkpoints (.pt) or their output directories: {checkpoint}")
    return str(checkpoint)

"""Read Cyran settings with deprecated Novyrix environment fallbacks."""
from __future__ import annotations

import os


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is not None:
        return value
    legacy_name = "NOVYRIX_" + name.removeprefix("CYRAN_") if name.startswith("CYRAN_") else ""
    if legacy_name:
        value = os.getenv(legacy_name)
        if value is not None:
            return value
    return default

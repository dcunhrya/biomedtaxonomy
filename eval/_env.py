"""Shared API key loader using standard environment variables or an optional --env-file."""
from __future__ import annotations

import os
from pathlib import Path


def load_api_key(var_names: tuple[str, ...], env_file: str | Path | None = None) -> str:
    """Resolve an API key from os.environ first, then an optional dotenv file."""
    for name in var_names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()

    if env_file is not None:
        path = Path(env_file).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Env file not found: {path}")
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            if key in var_names:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    names_str = " or ".join(var_names)
    raise RuntimeError(
        f"{names_str} not found in environment. Export {var_names[0]} or pass --env-file <path>."
    )

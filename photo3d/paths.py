"""Emplacements des fichiers de l'application."""
from __future__ import annotations

import json
import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
ENGINES_DIR = APP_ROOT / "engines_ext"
PROJECTS_DIR = Path(os.path.expanduser("~/Documents/Photo3D"))
CONFIG_FILE = Path(os.path.expanduser("~/Library/Application Support/Photo3D/config.json"))
VERSION_FILE = APP_ROOT / "VERSION"


def version() -> str:
    try:
        return VERSION_FILE.read_text().strip()
    except OSError:
        return "dev"


def load_config() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except OSError:
        pass

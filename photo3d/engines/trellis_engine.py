"""Moteur local TRELLIS.2 (Microsoft, licence MIT) via le portage Apple Silicon « trellis-mac ».

Bien meilleure qualité que TripoSR, mais demande ~18 Go de mémoire pendant le calcul
(24 Go conseillés) et environ 15 Go de poids. Installation séparée : tools/install_trellis.command
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from ..paths import ENGINES_DIR

TRELLIS_DIR = ENGINES_DIR / "trellis-mac"


def available() -> bool:
    return (TRELLIS_DIR / ".venv" / "bin" / "python").exists() and (TRELLIS_DIR / "generate.py").exists()


def generate(image_path: str, out_dir: Path, seed: int = 42, log=print):
    import trimesh
    if not available():
        raise RuntimeError("TRELLIS.2 n'est pas installé (lance tools/install_trellis.command).")
    stem = out_dir / "trellis"
    cmd = [str(TRELLIS_DIR / ".venv" / "bin" / "python"), "generate.py", str(image_path),
           "--no-texture", "--seed", str(seed), "--output", str(stem)]
    log("TRELLIS.2 : génération en cours (3 à 10 minutes selon le Mac)…")
    proc = subprocess.Popen(cmd, cwd=TRELLIS_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail = (tail + [line])[-15:]
            log("  " + line[-160:])
    if proc.wait() != 0:
        raise RuntimeError("TRELLIS.2 a échoué :\n" + "\n".join(tail))
    for ext in (".obj", ".glb"):
        p = Path(str(stem) + ext)
        if p.exists():
            return trimesh.load(p, force="mesh")
    raise RuntimeError("TRELLIS.2 n'a produit aucun fichier.")

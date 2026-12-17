"""Moteur cloud optionnel : Hi3D (Hitem3D) via fal.ai — payant à l'usage, clé API requise."""
from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

ENDPOINT = "hitem3d/hi3d/v3.0/image-to-3d"


def available(key: str | None) -> bool:
    return bool(key or os.environ.get("FAL_KEY"))


def _find_model_url(obj):
    if isinstance(obj, str):
        low = obj.lower().split("?")[0]
        if obj.startswith("http") and low.endswith((".glb", ".obj", ".stl", ".ply")):
            return obj
        return None
    if isinstance(obj, dict):
        for k in ("model_glb", "model_mesh", "mesh", "glb", "model"):
            if k in obj:
                u = _find_model_url(obj[k])
                if u:
                    return u
        for v in obj.values():
            u = _find_model_url(v)
            if u:
                return u
    if isinstance(obj, (list, tuple)):
        for v in obj:
            u = _find_model_url(v)
            if u:
                return u
    return None


def generate(image_path: str, key: str, log=print):
    import fal_client
    import trimesh
    os.environ["FAL_KEY"] = key or os.environ.get("FAL_KEY", "")
    log("Envoi de la photo à Hi3D (fal.ai)…")
    url = fal_client.upload_file(image_path)

    def on_update(update):
        for l in getattr(update, "logs", None) or []:
            log("  " + str(l.get("message", ""))[:160])

    result = fal_client.subscribe(ENDPOINT, arguments={"image_url": url}, with_logs=True,
                                  on_queue_update=on_update)
    murl = _find_model_url(result)
    if not murl:
        raise RuntimeError(f"Réponse Hi3D inattendue : {str(result)[:400]}")
    ext = Path(murl.split("?")[0]).suffix
    tmp = Path(tempfile.mkdtemp()) / f"hi3d{ext}"
    log("Téléchargement du modèle…")
    urllib.request.urlretrieve(murl, tmp)
    return trimesh.load(tmp, force="mesh")

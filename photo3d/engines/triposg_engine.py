"""Moteur local TripoSG (VAST-AI, licence MIT), adapté à Apple Silicon (MPS).

Forme bien plus détaillée et plus lisse que TripoSR (modèle de 1,5 milliard de paramètres,
2025), mais sans couleurs : idéal pour l'impression. Poids téléchargés au premier usage
(environ 6 Go). Calcul en demi-précision sur le GPU Apple.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "vendor"
REPO = "VAST-AI/TripoSG"
_pipe = None
_device = None


def _load(log=print):
    global _pipe, _device
    if _pipe is not None:
        return
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import torch
    from huggingface_hub import snapshot_download
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    log("Chargement de TripoSG (premier lancement : téléchargement ~6 Go, une seule fois)…")
    local = snapshot_download(REPO)
    _device = "mps" if torch.backends.mps.is_available() else "cpu"
    # bfloat16 : même plage de valeurs que le 32 bits (pas de débordement), deux fois moins
    # de mémoire ; le décodage de la forme se fait ensuite en 32 bits complet
    dtype = torch.bfloat16 if _device == "mps" else torch.float32
    # tout le modèle dans la même précision : le GPU Apple refuse de mélanger 16 et 32 bits
    # dans une même multiplication (plantage net de l'application sinon)
    _pipe = TripoSGPipeline.from_pretrained(local).to(_device, dtype)
    # décodage par petits lots : ~6 000 points à la fois tiennent dans 16 Go de mémoire unifiée
    _pipe.decode_chunks = 6000 if _device == "mps" else 20000
    _pipe.decode_fp32 = True
    log(f"TripoSG prêt (calcul sur {'GPU Apple' if _device == 'mps' else 'CPU'}).")


def generate(rgba, steps: int = 50, guidance: float = 7.0, detail: int = 9, seed: int = 42, log=print):
    """rgba : image PIL détourée (fond transparent). detail : 8 (rapide) à 9 (fin)."""
    import torch
    import trimesh
    from ..core.cutout import square_on_background

    _load(log)
    img = square_on_background(rgba, bg=(255, 255, 255), padding=0.1)
    log(f"Génération de la forme ({steps} étapes)…")
    t0 = time.time()

    def on_step(pipe, i, t, kw):
        if i % 10 == 0:
            log(f"  étape {i}/{steps} ({time.time() - t0:.0f} s)")
        return kw

    with torch.no_grad():
        out = _pipe(
            image=img,
            generator=torch.Generator(device="cpu").manual_seed(int(seed)),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            use_flash_decoder=False,            # le décodeur rapide dépend de CUDA
            dense_octree_depth=8,
            hierarchical_octree_depth=int(detail),
            callback_on_step_end=on_step,
        )
    if _device == "mps":
        torch.mps.empty_cache()
    if not out.meshes:
        raise RuntimeError("TripoSG n'a pas réussi à extraire une surface : essaie une autre photo.")
    m = out.meshes[0]
    log(f"Forme extraite : {len(m.faces):,} triangles.".replace(",", " "))
    mesh = trimesh.Trimesh(m.vertices, m.faces, process=True)
    _sanity_check(mesh)
    return mesh


def _sanity_check(mesh):
    """Refuse une forme manifestement aberrante (plaque, boîte) au lieu de l'afficher."""
    import numpy as np
    ext = np.asarray(mesh.extents, dtype=float)
    lo, hi = mesh.bounds
    touches = int((np.abs(lo) > 0.98).sum() + (np.abs(hi) > 0.98).sum())  # bords de la grille
    if ext.min() <= 0 or ext.max() / ext.min() > 12 or touches >= 4:
        raise RuntimeError(
            "TripoSG a produit une forme incohérente (calcul faussé sur le GPU). "
            "Réessaie, ou utilise TripoSR en attendant.")


def unload():
    """Libère la mémoire occupée par TripoSG (avant d'utiliser un autre moteur)."""
    global _pipe
    if _pipe is None:
        return
    _pipe = None
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

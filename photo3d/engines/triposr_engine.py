"""Moteur local TripoSR (Stability AI & Tripo AI, licence MIT).

Léger (~1,7 Go de poids), fonctionne sur tous les Mac Apple Silicon, y compris 8 Go.
Produit une forme avec couleurs par sommet.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

VENDOR = Path(__file__).resolve().parent.parent / "vendor"
_model = None
_rembg_session = None
_device = None


def _install_mcubes_shim():
    """TripoSR attend la bibliothèque `torchmcubes` (compilation C++/CUDA pénible sur Mac).
    On la remplace par le marching cubes de scikit-image, qui donne le même résultat."""
    if "torchmcubes" in sys.modules:
        return
    try:
        import torchmcubes  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("torchmcubes")

    def marching_cubes(vol, thresh):
        import torch
        from skimage.measure import marching_cubes as mc
        v = vol.detach().float().cpu().numpy()
        verts, faces, _, _ = mc(v, level=float(thresh))
        verts = np.ascontiguousarray(verts[:, ::-1])  # même ordre d'axes que torchmcubes
        return torch.from_numpy(verts).float(), torch.from_numpy(faces.astype(np.int64))

    mod.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = mod


def _load(log=print):
    global _model, _rembg_session, _device
    if _model is not None:
        return
    _install_mcubes_shim()
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import torch
    import rembg
    from tsr.system import TSR

    log("Chargement de TripoSR (premier lancement : téléchargement ~1,7 Go)…")
    model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(8192)
    _device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(_device)
    _model = model
    _rembg_session = rembg.new_session()
    log(f"TripoSR prêt (calcul sur {'GPU Apple' if _device == 'mps' else 'CPU'}).")


def generate(image_path: str, resolution: int = 256, foreground_ratio: float = 0.85, log=print):
    import torch
    import trimesh
    from PIL import Image

    _load(log)
    from tsr.utils import remove_background, resize_foreground

    global _device
    img = Image.open(image_path)
    img = remove_background(img, _rembg_session)
    img = resize_foreground(img, foreground_ratio)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
    img = Image.fromarray((arr * 255.0).astype(np.uint8))
    cleaned = Path(image_path).with_name("photo_detouree.png")
    img.save(cleaned)

    log("Reconstruction 3D…")
    try:
        with torch.no_grad():
            codes = _model([img], device=_device)
        meshes = _model.extract_mesh(codes, True, resolution=resolution)
    except Exception as e:  # certaines opérations peuvent manquer sur MPS : repli CPU
        if _device != "mps":
            raise
        log(f"GPU Apple indisponible pour cette étape ({e.__class__.__name__}), passage sur CPU…")
        _model.to("cpu")
        _device = "cpu"
        with torch.no_grad():
            codes = _model([img], device=_device)
        meshes = _model.extract_mesh(codes, True, resolution=resolution)
    mesh = meshes[0]
    trimesh.repair.fix_normals(mesh)
    return mesh, str(cleaned)

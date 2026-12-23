"""Détourage de la photo avant la modélisation 3D.

- Si la photo a déjà un fond transparent exploitable (PNG détouré par l'utilisateur),
  on la garde telle quelle.
- Sinon, détourage automatique avec IS-Net (DIS, Apache 2.0) via rembg : contours plus nets
  que l'ancien modèle u2net, pour ~1,2 Go de mémoire (BiRefNet en demande plus de 7).
- Nettoyage : on ne garde que le sujet principal (les petites taches isolées sont supprimées).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL = "isnet-general-use"   # IS-Net (Apache 2.0) : contours nets, ~1 Go de mémoire
_session = None


def _get_session(log=print):
    global _session
    if _session is None:
        import rembg
        log("Chargement du détourage IS-Net (premier lancement : téléchargement ~170 Mo)…")
        _session = rembg.new_session(MODEL)
    return _session


def has_useful_alpha(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA") and not (img.mode == "P" and "transparency" in img.info):
        return False
    a = np.asarray(img.convert("RGBA"))[:, :, 3]
    transparent = (a < 16).mean()
    opaque = (a > 240).mean()
    return transparent > 0.02 and opaque > 0.02


def _keep_main_subject(alpha: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    mask = alpha > 127
    lab, n = ndimage.label(mask)
    if n <= 1:
        return alpha
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= 0.05 * sizes.max())[0])
    # on garde le flou des bords autour des zones conservées
    keep = ndimage.binary_dilation(keep, iterations=3)
    return np.where(keep, alpha, 0).astype(np.uint8)


def cutout(image_path: str, out_path: str, log=print) -> Image.Image:
    """Renvoie l'image RGBA détourée et l'enregistre en PNG transparent."""
    img = ImageOps.exif_transpose(Image.open(image_path))
    if has_useful_alpha(img):
        log("La photo a déjà un fond transparent : détourage automatique ignoré.")
        rgba = img.convert("RGBA")
    else:
        import rembg
        rgb = img.convert("RGB")
        # BiRefNet travaille en 1024 px ; inutile de lui donner une photo de 48 Mpx
        if max(rgb.size) > 2048:
            rgb.thumbnail((2048, 2048), Image.LANCZOS)
        log("Détourage du sujet…")
        rgba = rembg.remove(rgb, session=_get_session(log), post_process_mask=True)
        release()
    arr = np.array(rgba)
    arr[:, :, 3] = _keep_main_subject(arr[:, :, 3])
    if (arr[:, :, 3] > 127).sum() < 500:
        raise ValueError("Aucun sujet détecté sur la photo : essaie un cadrage plus serré ou un fond plus simple.")
    out = Image.fromarray(arr, "RGBA")
    out.save(out_path)
    return out


def _bbox(alpha: np.ndarray):
    ys, xs = np.where(alpha > 16)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def square_on_background(rgba: Image.Image, bg=(255, 255, 255), padding: float = 0.1,
                         size: int | None = None) -> Image.Image:
    """Recadre sur le sujet, le pose sur un fond uni et ajoute une marge carrée."""
    arr = np.asarray(rgba)
    x0, y0, x1, y1 = _bbox(arr[:, :, 3])
    crop = rgba.crop((x0, y0, x1, y1))
    w, h = crop.size
    side = int(max(w, h) * (1 + 2 * padding))
    canvas = Image.new("RGBA", (side, side), bg + (255,))
    canvas.alpha_composite(crop, ((side - w) // 2, (side - h) // 2))
    out = canvas.convert("RGB")
    if size:
        out = out.resize((size, size), Image.LANCZOS)
    return out


def release():
    """Libère la mémoire du modèle de détourage avant la génération 3D."""
    global _session
    _session = None
    import gc
    gc.collect()

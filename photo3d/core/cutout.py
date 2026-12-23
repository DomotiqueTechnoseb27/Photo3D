"""Détourage de la photo avant la modélisation 3D.

- Si la photo a déjà un fond transparent exploitable (PNG détouré par l'utilisateur),
  on la garde telle quelle.
- Sinon, détourage natif de macOS (Vision, le même que « Copier le sujet » dans Photos) ;
  en secours, IS-Net (DIS, Apache 2.0) via rembg.
- Option « boucher les trous » : comble les vides étroits dans la silhouette (cou, menton…).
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
        log("Chargement du détourage IS-Net…")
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


def _apple_vision(src_png: str, out_png: str, log=print):
    """Détourage natif de macOS (Vision, « Copier le sujet »), macOS 14 ou plus récent.
    Rapide (Neural Engine), très peu de mémoire, excellent sur les sujets peu contrastés.
    Renvoie le masque (uint8, 0-255) à la taille de l'image source."""
    import Quartz
    import Vision
    from Foundation import NSURL, NSDictionary

    stage = "préparation"
    try:
        url = NSURL.fileURLWithPath_(src_png)
        req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
        results = None
        # deux façons d'ouvrir l'image : par son fichier, puis en image Core Graphics
        for how in ("fichier", "CGImage"):
            stage = f"ouverture ({how})"
            if how == "fichier":
                handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, NSDictionary.dictionary())
            else:
                srcimg = Quartz.CGImageSourceCreateWithURL(url, None)
                cg = Quartz.CGImageSourceCreateImageAtIndex(srcimg, 0, None)
                handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, NSDictionary.dictionary())
            stage = f"analyse ({how})"
            try:
                res = handler.performRequests_error_([req], None)
                ok, err = res if isinstance(res, tuple) else (res, None)
                if not ok:
                    raise RuntimeError(f"Vision a refusé la requête : {err}")
                results = req.results()
                break
            except Exception as e:
                log(f"  macOS, {stage} : {e.__class__.__name__}: {e}")
                if how == "CGImage":
                    raise
        stage = "résultats"
        if not results:
            raise ValueError("aucun sujet détecté par macOS")
        obs = results[0]
        stage = "instances"
        instances = obs.allInstances()
    except Exception as e:
        raise RuntimeError(f"{e.__class__.__name__}: {e} (étape : {stage})") from e
    src_size = Image.open(src_png).size

    # Méthode A : masque à l'échelle de l'image, lu directement en mémoire
    try:
        res = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(instances, handler, None)
        buf, err = res if isinstance(res, tuple) else (res, None)
        if buf is None:
            raise RuntimeError(err)
        mask = _pixelbuffer_to_array(buf)
        if mask.shape[::-1] != src_size:
            mask = np.array(Image.fromarray(mask).resize(src_size, Image.BILINEAR))
        return mask
    except Exception as e:
        log(f"  macOS, méthode A indisponible ({e.__class__.__name__}: {e}), méthode B…")

    # Méthode B : image détourée rendue par Core Image puis relue
    import Quartz
    res = obs.generateMaskedImageOfInstances_fromRequestHandler_croppedToInstancesExtent_error_(
        instances, handler, False, None)
    buf, err = res if isinstance(res, tuple) else (res, None)
    if buf is None:
        raise RuntimeError(f"Vision : {err}")
    ci = Quartz.CIImage.imageWithCVPixelBuffer_(buf)
    ctx = Quartz.CIContext.contextWithOptions_(None)
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    res = ctx.writePNGRepresentationOfImage_toURL_format_colorSpace_options_error_(
        ci, NSURL.fileURLWithPath_(out_png), Quartz.kCIFormatRGBA8, cs, {}, None)
    ok, err = res if isinstance(res, tuple) else (res, None)
    if not ok:
        raise RuntimeError(f"écriture PNG : {err}")
    a = np.array(Image.open(out_png).convert("RGBA"))[:, :, 3]
    if a.shape[::-1] != src_size:
        a = np.array(Image.fromarray(a).resize(src_size, Image.BILINEAR))
    return a


def _pixelbuffer_to_array(buf) -> np.ndarray:
    """CVPixelBuffer (masque 1 canal, float32 ou 8 bits) -> tableau uint8."""
    import Quartz
    Quartz.CVPixelBufferLockBaseAddress(buf, 1)
    try:
        w = Quartz.CVPixelBufferGetWidth(buf)
        h = Quartz.CVPixelBufferGetHeight(buf)
        bpr = Quartz.CVPixelBufferGetBytesPerRow(buf)
        fmt = Quartz.CVPixelBufferGetPixelFormatType(buf)
        base = Quartz.CVPixelBufferGetBaseAddress(buf)
        raw = bytes(base.as_buffer(bpr * h))
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(buf, 1)
    if fmt == Quartz.kCVPixelFormatType_OneComponent32Float:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(h, bpr // 4)[:, :w]
        return (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, bpr)[:, :w]
    return arr.copy()


def apple_available() -> bool:
    import platform
    if platform.system() != "Darwin":
        return False
    try:
        major = int(platform.mac_ver()[0].split(".")[0])
        import Vision  # noqa: F401
    except Exception:
        return False
    return major >= 14


def fill_gaps(rgba: Image.Image, strength: float = 0.01) -> tuple[Image.Image, int]:
    """Bouche les trous et les entailles étroites dans la silhouette (cou, menton, entre-doigts…),
    puis recolore ces zones à partir des pixels voisins du sujet. Renvoie (image, pixels ajoutés)."""
    from scipy import ndimage
    arr = np.array(rgba)
    mask = arr[:, :, 3] > 127
    if mask.sum() == 0:
        return rgba, 0
    ys, _ = np.where(mask)
    r = max(2, int(strength * (ys.max() - ys.min())))
    pad = r + 2
    st = ndimage.generate_binary_structure(2, 1)
    closed = ndimage.binary_closing(np.pad(mask, pad), structure=st, iterations=r)[pad:-pad, pad:-pad]
    closed = ndimage.binary_fill_holes(closed)
    added = closed & ~mask
    n = int(added.sum())
    if n:
        # couleur du pixel du sujet le plus proche, puis léger flou pour fondre la jonction
        _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        filled = arr[iy, ix, :3].astype(np.float32)
        soft = np.stack([ndimage.uniform_filter(filled[:, :, c], 5) for c in range(3)], -1)
        arr[:, :, :3] = np.where(added[:, :, None], soft, arr[:, :, :3]).astype(np.uint8)
        arr[:, :, 3] = np.where(added, 255, arr[:, :, 3])
    return Image.fromarray(arr, "RGBA"), n


def cutout(image_path: str, out_path: str, method: str = "auto", fill: bool = True,
           log=print) -> Image.Image:
    """Renvoie l'image RGBA détourée et l'enregistre en PNG transparent.
    method : "auto" (Apple si disponible, sinon IS-Net), "apple" ou "isnet"."""
    img = ImageOps.exif_transpose(Image.open(image_path))
    if has_useful_alpha(img):
        log("La photo a déjà un fond transparent : détourage automatique ignoré.")
        rgba = img.convert("RGBA")
    else:
        rgb = img.convert("RGB")
        if max(rgb.size) > 2048:
            rgb.thumbnail((2048, 2048), Image.LANCZOS)
        rgba = None
        if method in ("auto", "apple") and apple_available():
            try:
                src = str(Path(out_path).with_name("photo_redressee.png"))
                rgb.save(src)
                log("Détourage du sujet (macOS)…")
                mask = _apple_vision(src, out_path, log=log)
                rgba = rgb.convert("RGBA")
                rgba.putalpha(Image.fromarray(mask))
                log("  détourage macOS réussi.")
            except Exception as e:
                log(f"Détourage macOS indisponible ({e}), passage sur IS-Net…")
                rgba = None
        elif method == "apple":
            log("Détourage macOS indisponible (macOS 14 Sonoma ou plus récent requis), passage sur IS-Net…")
        if rgba is None:
            import rembg
            log("Détourage du sujet (IS-Net)…")
            rgba = rembg.remove(rgb, session=_get_session(log), post_process_mask=False)
            release()
    arr = np.array(rgba)
    # silhouette franche : une zone semi-transparente donnerait un « fantôme » en 3D
    from scipy import ndimage
    a = arr[:, :, 3]
    hard = (a >= 64).astype(np.float32)
    arr[:, :, 3] = (ndimage.uniform_filter(hard, 3) * 255).astype(np.uint8)
    arr[:, :, 3] = _keep_main_subject(arr[:, :, 3])
    if (arr[:, :, 3] > 127).sum() < 500:
        raise ValueError("Aucun sujet détecté sur la photo : essaie un cadrage plus serré ou un fond plus simple.")
    arr = _clean_edges(arr)
    out = Image.fromarray(arr, "RGBA")
    if fill:
        out, n = fill_gaps(out)
        if n:
            log(f"Trous bouchés dans la silhouette : {n:,} pixels.".replace(",", " "))
    out.save(out_path)
    return out


def _clean_edges(arr: np.ndarray, width: int = 2) -> np.ndarray:
    """Supprime le liseré de couleur du fond autour du sujet : les pixels du bord prennent
    la couleur du pixel intérieur le plus proche."""
    from scipy import ndimage
    mask = arr[:, :, 3] > 127
    inner = ndimage.binary_erosion(mask, iterations=width)
    if inner.sum() < 100:
        return arr
    edge = (arr[:, :, 3] > 0) & ~inner
    _, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True)
    out = arr.copy()
    out[edge, :3] = arr[iy[edge], ix[edge], :3]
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

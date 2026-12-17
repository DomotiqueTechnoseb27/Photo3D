"""Transforme un modèle + une segmentation en pièces solides imprimables et assemblables.

Principe :
1. on construit un champ volumique « quelle pièce occupe ce point de l'espace »
   à partir de la segmentation de surface (plus proche voisin + lissage) ;
2. chaque région devient un solide fermé (marching cubes) qui partage exactement
   sa frontière avec ses voisines ;
3. pièce = modèle ∩ région (booléens manifold3d) : la surface extérieure garde tous
   les détails du modèle, seules les coupes internes sont calculées ;
4. on ajoute un téton (pièce A) et un logement avec jeu (pièce B) à chaque jonction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
import manifold3d as m3d
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .meshprep import trimesh_to_manifold, manifold_to_trimesh


@dataclass
class Part:
    index: int                      # 0-based
    name: str
    color: str                      # "#RRGGBB"
    solid: m3d.Manifold
    pegs: list = field(default_factory=list)    # textes descriptifs
    female_faces: list = field(default_factory=list)  # (normale sortante, aire) des faces à logement
    male_faces: list = field(default_factory=list)    # (direction du téton, aire)

    @property
    def volume(self) -> float:
        return float(self.solid.volume())


# ----------------------------------------------------------------------------- régions

def _region_solids(points: np.ndarray, labels: np.ndarray, n: int, bounds: np.ndarray,
                   pitch: float, smooth: float, log=print) -> list[m3d.Manifold | None]:
    lo = bounds[0] - 4 * pitch
    hi = bounds[1] + 4 * pitch
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    axes = [lo[i] + np.arange(shape[i]) * pitch for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
    log(f"Champ volumique {shape[0]}×{shape[1]}×{shape[2]} ({len(grid)/1e6:.1f} M points)…")
    _, nn = cKDTree(points).query(grid, workers=-1)
    L = labels[nn].reshape(shape)
    del grid, gx, gy, gz
    S = np.empty((n, *shape), dtype=np.float32)
    for i in range(n):
        S[i] = gaussian_filter((L == i).astype(np.float32), smooth, mode="nearest")
    if n >= 2:
        top2 = np.partition(S, -2, axis=0)
        first, second = top2[-1], top2[-2]
    else:
        first, second = S[0], np.zeros_like(S[0])
    regions = []
    for i in range(n):
        other = np.where(S[i] >= first, second, first)
        f = S[i] - other
        f = np.pad(f, 1, mode="constant", constant_values=-1.0)
        if f.max() <= 0:
            regions.append(None)
            continue
        verts, faces, _, _ = marching_cubes(f, level=0.0)
        verts = (verts - 1.0) * pitch + lo
        tm = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
        if tm.volume < 0:
            tm.invert()
        try:
            regions.append(trimesh_to_manifold(tm))
        except ValueError:
            trimesh.repair.fix_normals(tm)
            try:
                regions.append(trimesh_to_manifold(tm))
            except ValueError as e:
                log(f"  région {i+1} irrégulière ({e}), approximation par enveloppe")
                regions.append(m3d.Manifold.hull_points(np.asarray(tm.vertices, dtype=np.float32)))
    return regions


def _clean_bodies(man: m3d.Manifold, min_frac: float = 0.01, min_vol: float = 2.0) -> m3d.Manifold:
    bodies = man.decompose()
    if len(bodies) <= 1:
        return man
    vols = np.array([b.volume() for b in bodies])
    keep = [b for b, v in zip(bodies, vols) if v >= max(min_vol, min_frac * vols.max())]
    return m3d.Manifold.batch_boolean(keep, m3d.OpType.Add) if keep else man


# ----------------------------------------------------------------------------- tétons

def _frame(origin: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Matrice 3x4 qui envoie l'axe Z local sur `normal`, origine en `origin`."""
    z = normal / np.linalg.norm(normal)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(t, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z, origin]).astype(np.float64)


def _cyl(origin, normal, r, h, z0=0.0, chamfer=0.0):
    seg = 48
    body = m3d.Manifold.cylinder(h - chamfer, r, r, seg)
    if chamfer > 0:
        tip = m3d.Manifold.cylinder(chamfer, r, max(r - chamfer, 0.3), seg).translate((0, 0, h - chamfer))
        body = body + tip
    return body.translate((0, 0, z0)).transform(_frame(origin, normal))


def _interface(ta: trimesh.Trimesh, tb: trimesh.Trimesh, tol: float):
    """Faces de A qui touchent B (la surface de coupe commune)."""
    d, _ = cKDTree(tb.vertices).query(ta.vertices, distance_upper_bound=tol)
    near = np.isfinite(d)
    fmask = near[ta.faces].all(1)
    if fmask.sum() < 6:
        return None
    faces = ta.faces[fmask]
    area = ta.area_faces[fmask]
    normal = (ta.face_normals[fmask] * area[:, None]).sum(0)
    if np.linalg.norm(normal) < 1e-9:
        return None
    normal /= np.linalg.norm(normal)
    # sommets de bord du patch : arêtes utilisées une seule fois
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(edges, axis=0, return_counts=True)
    border = np.unique(uniq[cnt == 1])
    inner = np.unique(faces)
    if len(border) == 0:
        return None
    dist, _ = cKDTree(ta.vertices[border]).query(ta.vertices[inner])
    k = np.argmax(dist)
    return dict(area=float(area.sum()), normal=normal, center=ta.vertices[inner[k]],
                clearance=float(dist[k]))


def _fits(cyl: m3d.Manifold, host: m3d.Manifold, ratio: float) -> bool:
    v = cyl.volume()
    return v > 0 and (cyl ^ host).volume() >= ratio * v


def add_pegs(parts: list[Part], pitch: float, clearance: float, peg_d_max: float, wall: float,
             log=print) -> list[str]:
    report = []
    tms = [manifold_to_trimesh(p.solid) for p in parts]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if tms[i].is_empty or tms[j].is_empty:
                continue
            bi, bj = tms[i].bounds, tms[j].bounds
            if np.any(bi[0] > bj[1] + pitch) or np.any(bj[0] > bi[1] + pitch):
                continue
            itf = _interface(tms[i], tms[j], tol=0.35 * pitch)
            if itf is None or itf["area"] < 15.0:  # simple contact sur une arête : ignoré
                continue
            # téton sur la plus petite pièce, logement dans la plus grande
            male, female = (i, j) if parts[i].volume <= parts[j].volume else (j, i)
            n = itf["normal"] if male == i else -itf["normal"]   # orienté de male -> female
            c = itf["center"]
            r = min(peg_d_max / 2, itf["clearance"] - wall - clearance)
            placed = False
            while r >= 1.0 and not placed:
                for h in (8.0, 6.0, 5.0, 4.0, 3.0):
                    h = min(h, 2.5 * 2 * r)
                    hole = _cyl(c, n, r + clearance, h + 0.4, z0=-0.05)
                    # contrôle : le logement + une paroi minimale doivent rester dans la pièce
                    probe = _cyl(c, n, r + clearance + wall, h + 0.4 + wall - 0.8, z0=0.8)
                    if _fits(probe, parts[female].solid, 0.97):
                        peg = _cyl(c, n, r, h, z0=-0.6, chamfer=min(0.5, r * 0.3))
                        parts[male].solid = parts[male].solid + peg
                        parts[female].solid = parts[female].solid - hole
                        parts[female].female_faces.append((-n, itf["area"]))
                        parts[male].male_faces.append((n, itf["area"]))
                        txt = (f"Pièce {male+1} → pièce {female+1} : téton Ø{2*r:.1f} mm × {h:.1f} mm "
                               f"(logement Ø{2*(r+clearance):.2f} mm)")
                        parts[male].pegs.append(txt)
                        report.append(txt)
                        placed = True
                        break
                r -= 0.5
            if not placed:
                txt = f"Pièces {i+1} et {j+1} : jonction trop fine pour un téton, à coller."
                report.append(txt)
            log("  " + report[-1])
    return report


# ----------------------------------------------------------------------------- découpe

def split_model(solid: m3d.Manifold, mesh: trimesh.Trimesh, face_labels: np.ndarray, n_parts: int,
                names: list[str], colors: list[str], resolution: int = 160, pegs: bool = True,
                clearance: float = 0.15, peg_d_max: float = 6.0, wall: float = 1.2,
                log=print) -> tuple[list[Part], list[str]]:
    bounds = mesh.bounds
    pitch = float(max(mesh.extents) / resolution)
    if n_parts == 1:
        parts = [Part(0, names[0], colors[0], solid)]
        return parts, []
    regions = _region_solids(mesh.triangles_center, face_labels, n_parts, bounds, pitch,
                             smooth=1.2, log=log)
    parts = []
    for i, reg in enumerate(regions):
        if reg is None:
            continue
        piece = _clean_bodies(solid ^ reg)
        if piece.is_empty() or piece.volume() < 1.0:
            log(f"  pièce {i+1} vide après découpe, ignorée")
            continue
        parts.append(Part(len(parts), names[i], colors[i], piece))
        log(f"  pièce {i+1} : {piece.volume()/1000:.1f} cm³")
    report = []
    if pegs and len(parts) > 1:
        log("Ajout des tétons d'assemblage…")
        report = add_pegs(parts, pitch, clearance, peg_d_max, wall, log=log)
    return parts, report


# ----------------------------------------------------------------------------- plateau

def lay_flat(part: Part) -> trimesh.Trimesh:
    """Oriente la pièce pour l'impression, posée sur Z = 0 :
    - si elle porte un logement : la plus grande face à logement sur le plateau (face plane) ;
    - sinon, si un téton pointe vers le bas : on retourne la pièce, téton vers le haut ;
    - sinon : orientation d'origine.
    Bambu Studio peut affiner ensuite (« Orientation automatique »)."""
    tm = manifold_to_trimesh(part.solid)
    if part.female_faces:
        n, _ = max(part.female_faces, key=lambda t: t[1])
        tm.apply_transform(trimesh.geometry.align_vectors(n, [0, 0, -1]))
    elif part.male_faces:
        n, _ = max(part.male_faces, key=lambda t: t[1])
        if n[2] < -0.3:
            tm.apply_transform(trimesh.geometry.align_vectors(n, [0, 0, 1]))
    tm.apply_translation([0, 0, -tm.bounds[0, 2]])
    return tm


def plate_layout(meshes: list[trimesh.Trimesh], bed=(330.0, 300.0), gap=6.0):
    """Rangement simple en étagères. Renvoie (maillages déplacés, tient_sur_le_plateau)."""
    order = sorted(range(len(meshes)), key=lambda k: -meshes[k].extents[1])
    placed = [None] * len(meshes)
    x = y = row_h = 0.0
    fits = True
    for k in order:
        m = meshes[k].copy()
        w, d = m.extents[0], m.extents[1]
        if x > 0 and x + w > bed[0]:
            x, y, row_h = 0.0, y + row_h + gap, 0.0
        m.apply_translation([x - m.bounds[0, 0] + 10, y - m.bounds[0, 1] + 10, -m.bounds[0, 2]])
        placed[k] = m
        x += w + gap
        row_h = max(row_h, d)
        if y + d > bed[1] or w > bed[0]:
            fits = False
    return placed, fits


def exploded(parts_tm: list[trimesh.Trimesh], factor: float = 0.35) -> list[trimesh.Trimesh]:
    allc = np.vstack([p.centroid for p in parts_tm]).mean(0)
    out = []
    for p in parts_tm:
        q = p.copy()
        q.apply_translation((p.centroid - allc) * factor)
        out.append(q)
    return out

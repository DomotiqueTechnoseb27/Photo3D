"""Préparation des maillages : nettoyage, mise à l'échelle, conversion vers manifold3d."""
from __future__ import annotations

import numpy as np
import trimesh
import manifold3d as m3d


def load_mesh(path: str) -> trimesh.Trimesh:
    obj = trimesh.load(path, force="mesh", process=True)
    if not isinstance(obj, trimesh.Trimesh) or len(obj.faces) == 0:
        raise ValueError("Impossible de lire un maillage dans ce fichier.")
    return obj


def clean(mesh: trimesh.Trimesh, min_area_frac: float = 0.02) -> trimesh.Trimesh:
    """Fusionne les sommets, supprime les faces dégénérées et les petits débris flottants."""
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        areas = np.array([c.area for c in comps])
        keep = [c for c, a in zip(comps, areas) if a >= min_area_frac * areas.max()]
        mesh = trimesh.util.concatenate(keep)
    trimesh.repair.fix_normals(mesh)
    return mesh


def rotate(mesh: trimesh.Trimesh, axis: str, degrees: float) -> trimesh.Trimesh:
    vec = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]
    mesh = mesh.copy()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(degrees), vec))
    return mesh


def to_print_scale(mesh: trimesh.Trimesh, height_mm: float) -> trimesh.Trimesh:
    """Met le modèle à la hauteur voulue (axe Z), centré en X/Y et posé sur Z = 0."""
    mesh = mesh.copy()
    h = mesh.extents[2]
    if h <= 0:
        raise ValueError("Modèle plat : hauteur nulle.")
    mesh.apply_scale(height_mm / h)
    b = mesh.bounds
    mesh.apply_translation([-(b[0, 0] + b[1, 0]) / 2, -(b[0, 1] + b[1, 1]) / 2, -b[0, 2]])
    return mesh


# --------------------------------------------------------------------------- manifold3d

def trimesh_to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    mm = m3d.Mesh(
        vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
    )
    mm.merge()
    man = m3d.Manifold(mm)
    if man.status() != m3d.Error.NoError:
        raise ValueError(f"maillage non étanche ({man.status()})")
    if man.volume() < 0:
        raise ValueError("orientation inversée")
    return man


def manifold_to_trimesh(man: m3d.Manifold) -> trimesh.Trimesh:
    out = man.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(out.vert_properties)[:, :3].astype(np.float64),
        faces=np.asarray(out.tri_verts).astype(np.int64),
        process=False,
    )


def make_solid(mesh: trimesh.Trimesh, log=print) -> tuple[m3d.Manifold, trimesh.Trimesh]:
    """Renvoie un solide étanche utilisable pour les opérations booléennes.

    1. essai direct ; 2. réparation légère (trous) ; 3. reconstruction par voxels.
    """
    try:
        return trimesh_to_manifold(mesh), mesh
    except ValueError as e:
        log(f"Maillage pas directement étanche ({e}), réparation…")
    m2 = mesh.copy()
    trimesh.repair.fill_holes(m2)
    trimesh.repair.fix_normals(m2)
    try:
        return trimesh_to_manifold(m2), m2
    except ValueError:
        log("Réparation insuffisante, reconstruction volumique (détails légèrement lissés)…")
    pitch = max(mesh.extents) / 320.0
    vox = mesh.voxelized(pitch).fill()
    m3 = vox.marching_cubes
    m3.apply_transform(vox.transform)
    trimesh.repair.fix_normals(m3)
    if mesh.visual.kind == "vertex":
        # on recopie les couleurs par plus proche voisin
        from scipy.spatial import cKDTree
        _, idx = cKDTree(mesh.vertices).query(m3.vertices)
        m3.visual.vertex_colors = mesh.visual.vertex_colors[idx]
    return trimesh_to_manifold(m3), m3


def vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray | None:
    try:
        if mesh.visual.kind == "vertex":
            return np.asarray(mesh.visual.vertex_colors)[:, :3]
        if mesh.visual.kind == "texture":
            return np.asarray(mesh.visual.to_color().vertex_colors)[:, :3]
    except Exception:
        pass
    return None


def smooth(mesh: trimesh.Trimesh, level: int) -> trimesh.Trimesh:
    """Lissage de Taubin (ne fait pas « fondre » le volume) : efface l'effet escalier.
    level : 0 (aucun) à 10 (fort)."""
    level = int(level)
    if level <= 0:
        return mesh
    m = mesh.copy()
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=4 * level)
    return m


def simplify(mesh: trimesh.Trimesh, max_faces: int = 400_000, log=print) -> trimesh.Trimesh:
    """Réduit les maillages trop lourds (sans perte visible à l'impression)."""
    if len(mesh.faces) <= max_faces:
        return mesh
    import fast_simplification
    from scipy.spatial import cKDTree
    v, f = fast_simplification.simplify(
        np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int64),
        target_reduction=1.0 - max_faces / len(mesh.faces))
    out = trimesh.Trimesh(v, f, process=True)
    vc = vertex_colors(mesh)
    if vc is not None:
        _, idx = cKDTree(mesh.vertices).query(out.vertices)
        out.visual.vertex_colors = np.c_[vc[idx], np.full(len(idx), 255)]
    log(f"Maillage allégé : {len(mesh.faces):,} → {len(out.faces):,} triangles.".replace(",", " "))
    return out

"""Découpe automatique d'un modèle 3D en pièces.

On échantillonne la surface en quelques milliers de points répartis uniformément
(indépendant du maillage d'origine), on relie chaque point à ses voisins, puis :

- mode « forme »    : coupes normalisées successives (Shi & Malik) sur ce graphe. Les liaisons
                      qui traversent un creux (cou, poignet, jonction bras/corps) sont faibles,
                      donc les coupes passent naturellement par là ;
- mode « couleurs » : regroupement des couleurs du modèle (modèles générés avec couleurs),
                      puis lissage, pour le multicolore.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2

from .meshprep import vertex_colors


class SurfaceGraph:
    def __init__(self, mesh: trimesh.Trimesh, n_points: int = 7000, k: int = 10, seed: int = 0):
        pts, fidx = trimesh.sample.sample_surface_even(mesh, n_points, seed=seed)
        if len(pts) < n_points * 0.6:  # repli si l'échantillonnage régulier est trop strict
            pts, fidx = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
        self.points = np.asarray(pts)
        self.normals = mesh.face_normals[fidx]
        self.face_index = fidx
        n = len(self.points)
        tree = cKDTree(self.points)
        dist, nb = tree.query(self.points, k=k + 1)
        a = np.repeat(np.arange(n), k)
        b = nb[:, 1:].ravel()
        d = dist[:, 1:].ravel()
        keep = a < b
        a, b, d = a[keep], b[keep], d[keep]
        # pas de pont entre deux surfaces qui se font face (ex. bras collé au corps)
        dot = (self.normals[a] * self.normals[b]).sum(1)
        ok = dot > -0.1
        self.a, self.b, self.dist, self.dot = a[ok], b[ok], d[ok], np.clip(dot[ok], -1, 1)
        self.n = n
        vc = vertex_colors(mesh)
        if vc is not None:
            _, vi = cKDTree(mesh.vertices).query(self.points)
            self.colors = vc[vi].astype(np.float64) / 255.0
        else:
            self.colors = None

    def affinity(self, color_weight: float = 0.0) -> sparse.csr_matrix:
        a, b = self.a, self.b
        diff = self.points[b] - self.points[a]
        # convexe si les normales « s'écartent » : (n_a - n_b) · (p_a - p_b) > 0
        convexity = ((self.normals[a] - self.normals[b]) * (-diff)).sum(1)
        convex = convexity >= -1e-9 * np.maximum(self.dist, 1e-9)
        ang = 1.0 - self.dot
        eta = np.where(convex, 0.05, 1.0)
        d = eta * ang / 0.02
        if self.colors is not None and color_weight > 0:
            dc = np.linalg.norm(self.colors[a] - self.colors[b], axis=1)
            d = d + color_weight * dc / 0.15
        w = np.exp(-d)
        return sparse.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(self.n, self.n)).tocsr()


# ----------------------------------------------------------------------------- coupes

def _best_bisection(W: sparse.csr_matrix, idx: np.ndarray, min_size: int):
    """Meilleure coupe normalisée d'un groupe. Renvoie (coût, masque) ou None."""
    if len(idx) < 2 * min_size:
        return None
    Ws = W[idx][:, idx].tocsr()
    deg = np.asarray(Ws.sum(axis=1)).ravel() + 1e-12
    total = deg.sum()

    def ncut_of(piece):
        vA = deg[piece].sum()
        cutv = Ws[piece][:, ~piece].sum()
        return cutv / vA + cutv / max(total - vA, 1e-12)

    ncomp, comp = csgraph.connected_components(Ws, directed=False)
    if ncomp > 1:  # morceaux déjà séparés : coupe gratuite
        sizes = np.bincount(comp)
        for c in np.argsort(sizes):
            if min_size <= sizes[c] <= len(idx) - min_size:
                return 0.0, comp == c
    Dm = sparse.diags(1.0 / np.sqrt(deg))
    M = Dm @ Ws @ Dm
    try:
        vals, vecs = eigsh(M, k=2, which="LA", tol=1e-5, maxiter=5000)
    except Exception:
        return None
    f = vecs[:, np.argsort(vals)[0]] / np.sqrt(deg)
    order = np.argsort(f)
    vol = deg[order].cumsum()
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    Wc = Ws.tocoo()
    lo_r = np.minimum(rank[Wc.row], rank[Wc.col])
    hi_r = np.maximum(rank[Wc.row], rank[Wc.col])
    keep = lo_r != hi_r
    delta = np.zeros(len(order) + 1)
    np.add.at(delta, lo_r[keep], Wc.data[keep] / 2)
    np.add.at(delta, hi_r[keep], -Wc.data[keep] / 2)
    cut = delta.cumsum()[:-1]
    ks = np.arange(len(order))
    valid = (ks + 1 >= min_size) & (len(order) - ks - 1 >= min_size)
    if not valid.any():
        return None
    ncut = np.where(valid, cut / np.maximum(vol, 1e-12) + cut / np.maximum(total - vol, 1e-12), np.inf)
    # On teste les meilleurs seuils, et on ne détache qu'un seul morceau connexe à la fois.
    best = None
    for k in np.argsort(ncut)[:6]:
        if not np.isfinite(ncut[k]):
            break
        mask = np.zeros(len(idx), dtype=bool)
        mask[order[: k + 1]] = True
        for side in (mask, ~mask):
            sub = np.where(side)[0]
            nc, cc = csgraph.connected_components(Ws[sub][:, sub], directed=False)
            for c in range(nc):
                piece = np.zeros(len(idx), dtype=bool)
                piece[sub[cc == c]] = True
                sz = piece.sum()
                if sz < min_size or len(idx) - sz < min_size:
                    continue
                val = ncut_of(piece)
                if best is None or val < best[0]:
                    best = (float(val), piece)
    return best


def _recursive_ncut(W: sparse.csr_matrix, n: int, k: int, min_size: int) -> np.ndarray:
    groups = [np.arange(n)]
    cache = {}
    while len(groups) < k:
        best = None
        for gi, g in enumerate(groups):
            key = (int(g[0]), len(g), int(g.sum()))
            if key not in cache:
                cache[key] = _best_bisection(W, g, min_size)
            res = cache[key]
            if res is not None and (best is None or res[0] < best[1]):
                best = (gi, res[0], res[1])
        if best is None:
            break
        gi, _, mask = best
        g = groups.pop(gi)
        groups += [g[mask], g[~mask]]
    lab = np.empty(n, dtype=int)
    for i, g in enumerate(groups):
        lab[g] = i
    return lab


def _by_color(G: SurfaceGraph, k: int, seed: int) -> np.ndarray:
    feat = G.colors * np.array([0.9, 1.2, 0.7])
    best, err = None, np.inf
    for s in range(5):
        cent, lab = kmeans2(feat, k, minit="++", seed=seed + s)
        e = ((feat - cent[lab]) ** 2).sum()
        if e < err:
            best, err = lab, e
    lab = best
    for _ in range(5):  # lissage par vote des voisins
        votes = np.zeros((G.n, k))
        np.add.at(votes, (G.a, lab[G.b]), 1)
        np.add.at(votes, (G.b, lab[G.a]), 1)
        votes[np.arange(G.n), lab] += 1.5
        lab = votes.argmax(1)
    return lab


def _merge_small_islands(G: SurfaceGraph, labels: np.ndarray, min_size: int) -> np.ndarray:
    for _ in range(8):
        same = labels[G.a] == labels[G.b]
        g = sparse.coo_matrix((np.ones(same.sum()), (G.a[same], G.b[same])), shape=(G.n, G.n))
        ncomp, comp = csgraph.connected_components(g, directed=False)
        sizes = np.bincount(comp, minlength=ncomp)
        small = [c for c in np.argsort(sizes) if sizes[c] < min_size]
        if not small:
            break
        changed = False
        ca, cb = comp[G.a], comp[G.b]
        for c in small:
            n1 = labels[G.b[(ca == c) & (cb != c)]]
            n2 = labels[G.a[(cb == c) & (ca != c)]]
            neigh = np.concatenate([n1, n2])
            cur = labels[comp == c][0]
            neigh = neigh[neigh != cur]
            if len(neigh):
                labels[comp == c] = np.bincount(neigh).argmax()
                changed = True
        if not changed:
            break
    return labels


def _compact_top_down(labels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Numérote les pièces de haut en bas (pièce 1 = la plus haute)."""
    uniq = np.unique(labels)
    zc = np.array([z[labels == u].mean() for u in uniq])
    order = uniq[np.argsort(-zc)]
    remap = np.zeros(labels.max() + 1, dtype=int)
    remap[order] = np.arange(len(order))
    return remap[labels]


def segment(mesh: trimesh.Trimesh, n_parts: int, mode: str = "forme", seed: int = 0,
            n_points: int = 7000, min_frac: float = 0.012):
    """Renvoie (étiquette de pièce pour chaque face du maillage, nombre de pièces)."""
    n_parts = int(max(1, n_parts))
    if n_parts == 1:
        return np.zeros(len(mesh.faces), dtype=int), 1
    G = SurfaceGraph(mesh, n_points=n_points, seed=seed)
    min_size = max(15, int(min_frac * G.n))
    if mode == "couleurs":
        if G.colors is None:
            raise ValueError("Ce modèle n'a pas de couleurs : utilise le mode « forme ».")
        lab = _by_color(G, n_parts, seed)
    else:
        lab = _recursive_ncut(G.affinity(), G.n, n_parts, min_size)
    lab = _merge_small_islands(G, lab.astype(int), min_size)
    lab = _compact_top_down(lab, G.points[:, 2])
    # report sur toutes les faces : vote des points voisins (frontières nettes)
    tree = cKDTree(G.points)
    _, nb = tree.query(mesh.triangles_center, k=4)
    votes = np.zeros((len(mesh.faces), lab.max() + 1))
    for j in range(nb.shape[1]):
        np.add.at(votes, (np.arange(len(mesh.faces)), lab[nb[:, j]]), 1.0 / (1 + j))
    full = votes.argmax(1)
    return full, int(full.max()) + 1


def merge_labels(labels: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Fusionne des pièces (numérotées à partir de 1 dans l'interface)."""
    labels = labels.copy()
    for g in groups:
        g = [x - 1 for x in g]
        for x in g[1:]:
            labels[labels == x] = g[0]
    uniq = np.unique(labels)
    remap = np.zeros(labels.max() + 1, dtype=int)
    remap[uniq] = np.arange(len(uniq))
    return remap[labels]


def parse_merge(text: str) -> list[list[int]]:
    """« 2+5, 3+4 » -> [[2, 5], [3, 4]]"""
    groups = []
    for chunk in (text or "").replace(";", ",").split(","):
        nums = [int(x) for x in chunk.replace("+", " ").split() if x.strip().isdigit()]
        if len(nums) >= 2:
            groups.append(nums)
    return groups

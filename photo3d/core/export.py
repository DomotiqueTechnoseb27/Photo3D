"""Exports : 3MF (Bambu Studio / tout slicer), STL, GLB d'aperçu."""
from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import trimesh

PALETTE = ["#E53935", "#1E88E5", "#43A047", "#FDD835", "#8E24AA", "#FB8C00", "#00ACC1",
           "#6D4C41", "#F06292", "#9E9E9E", "#212121", "#FAFAFA"]

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


def _mesh_xml(m: trimesh.Trimesh) -> str:
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    verts = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in v)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    return f"<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh>"


def write_3mf(path: str, meshes: list[trimesh.Trimesh], names: list[str], colors: list[str],
              single_object: bool = False, title: str = "Photo3D"):
    """single_object=True : un seul objet composé de plusieurs parties (multicolore en un tirage).
    Sinon : un objet par pièce (impression séparée puis assemblage)."""
    mats = "".join(
        f'<base name="{escape(n)}" displaycolor="{c.upper()}FF"/>' for n, c in zip(names, colors))
    res = [f'<basematerials id="1">{mats}</basematerials>']
    ids = []
    for k, (m, n) in enumerate(zip(meshes, names)):
        oid = k + 2
        ids.append(oid)
        res.append(f'<object id="{oid}" type="model" pid="1" pindex="{k}" name="{escape(n)}">'
                   f'{_mesh_xml(m)}</object>')
    if single_object:
        comp_id = len(meshes) + 2
        comps = "".join(f'<component objectid="{i}"/>' for i in ids)
        res.append(f'<object id="{comp_id}" type="model" name="{escape(title)}">'
                   f'<components>{comps}</components></object>')
        build = f'<item objectid="{comp_id}"/>'
    else:
        build = "".join(f'<item objectid="{i}"/>' for i in ids)
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="fr-FR" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">{escape(title)}</metadata>'
        '<metadata name="Application">Photo3D</metadata>'
        f'<resources>{"".join(res)}</resources><build>{build}</build></model>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)


def write_stl_zip(path: str, meshes: list[trimesh.Trimesh], names: list[str]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for m, n in zip(meshes, names):
            buf = io.BytesIO()
            m.export(buf, file_type="stl")
            z.writestr(f"{safe_name(n)}.stl", buf.getvalue())


def preview_glb(path: str, meshes: list[trimesh.Trimesh], colors: list[str]):
    """GLB d'aperçu : une couleur unie par pièce. Converti en Y vers le haut pour l'affichage."""
    scene = trimesh.Scene()
    to_y_up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    for k, (m, c) in enumerate(zip(meshes, colors)):
        q = m.copy()
        q.apply_transform(to_y_up)
        rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
        q.visual = trimesh.visual.ColorVisuals(q, vertex_colors=np.tile(rgb + [255], (len(q.vertices), 1)))
        scene.add_geometry(q, geom_name=f"piece_{k+1}")
    scene.export(path)


def mesh_preview_glb(path: str, mesh: trimesh.Trimesh):
    q = mesh.copy()
    q.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    if q.visual.kind != "vertex":
        q.visual = trimesh.visual.ColorVisuals(q, vertex_colors=np.tile([190, 190, 200, 255], (len(q.vertices), 1)))
    q.export(path)


def labels_preview_glb(path: str, mesh: trimesh.Trimesh, face_labels: np.ndarray, colors: list[str]):
    """Aperçu de la segmentation : chaque pièce dans sa couleur, faces non partagées pour des bords nets."""
    parts = []
    for i in range(int(face_labels.max()) + 1):
        sel = np.where(face_labels == i)[0]
        if len(sel):
            parts.append(mesh.submesh([sel], append=True))
        else:
            parts.append(trimesh.Trimesh())
    keep = [(p, c) for p, c in zip(parts, colors) if len(p.faces)]
    preview_glb(path, [p for p, _ in keep], [c for _, c in keep])


def safe_name(s: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in " _-" else "_" for ch in s).strip()
    return keep or "piece"

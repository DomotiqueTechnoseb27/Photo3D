"""Photo3D — de la photo à la figurine imprimable en plusieurs couleurs.

Interface locale (Gradio) affichée dans une fenêtre Mac native (pywebview).
"""
from __future__ import annotations

import datetime as dt
import platform
import queue
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import gradio as gr
import numpy as np

from . import paths
from .core import meshprep, segment, split, export, cutout
from .engines import triposr_engine, triposg_engine, trellis_engine, fal_engine

ENGINE_TRIPO = "TripoSR — local, rapide, avec couleurs"
ENGINE_TRIPOSG = "TripoSG — local, forme très détaillée, sans couleurs (recommandé pour imprimer)"
ENGINE_TRELLIS = "TRELLIS.2 — local, gratuit, haute qualité (24 Go conseillés)"
ENGINE_HI3D = "Hi3D — cloud, payant à l'usage (clé fal.ai)"


# ----------------------------------------------------------------------------- utilitaires

def mac_memory_gb() -> float | None:
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
        return int(out.stdout.strip()) / 1024 ** 3
    except Exception:
        return None


def engine_choices():
    cfg = paths.load_config()
    ch = [ENGINE_TRIPOSG, ENGINE_TRIPO]
    if trellis_engine.available():
        ch.append(ENGINE_TRELLIS)
    if fal_engine.available(cfg.get("fal_key")):
        ch.append(ENGINE_HI3D)
    return ch


def new_project_dir(hint: str = "modele") -> Path:
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%Hh%M%S")
    d = paths.PROJECTS_DIR / f"{stamp}_{export.safe_name(hint)[:30]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_logged(fn, *args):
    """Exécute fn(log, *args) dans un fil séparé et renvoie le journal au fur et à mesure.
    Produit des tuples (journal, résultat_ou_None, erreur_ou_None)."""
    q: queue.Queue = queue.Queue()
    lines: list[str] = []
    box = {}

    def log(msg):
        q.put(str(msg))
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # copie dans le journal

    def worker():
        try:
            box["res"] = fn(log, *args)
        except Exception as e:  # on remonte l'erreur lisiblement
            box["err"] = e
            q.put("ERREUR : " + str(e))
            q.put(traceback.format_exc(limit=3))

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    while t.is_alive() or not q.empty():
        changed = False
        try:
            while True:
                lines.append(q.get(timeout=0.4))
                changed = True
        except queue.Empty:
            pass
        if changed:
            yield "\n".join(lines[-40:]), None, None
    yield "\n".join(lines[-40:]), box.get("res"), box.get("err")


def hex_ok(c: str) -> str:
    c = (c or "").strip()
    if not c.startswith("#"):
        c = "#" + c
    try:
        int(c[1:7], 16)
        return c[:7].upper() if len(c) >= 7 else "#9E9E9E"
    except ValueError:
        return "#9E9E9E"


# ----------------------------------------------------------------------------- étape 1

def _derive(state, height, smooth_level, log=print):
    """Modèle final = modèle brut (orienté) + lissage + mise à l'échelle."""
    m = meshprep.smooth(state["raw"], smooth_level)
    m = meshprep.to_print_scale(m, height)
    state.update(mesh=m, labels=None, n=0, names=[], colors=[], parts=None)
    pdir = state["dir"]
    m.export(pdir / "modele.ply")
    glb = pdir / f"apercu_modele_{int(time.time() * 1000)}.glb"   # nom unique : force le rafraîchissement
    for old in pdir.glob("apercu_modele_*.glb"):
        old.unlink(missing_ok=True)
    export.mesh_preview_glb(str(glb), m)
    return str(glb)


def _prepare_model(log, raw_mesh, state, height, smooth_level, src_name, yup: bool):
    m = raw_mesh
    if yup:  # GLB / modèles cloud : Y vers le haut -> Z vers le haut pour l'impression
        m = meshprep.rotate(m, "x", 90)
    m = meshprep.clean(m)
    m = meshprep.simplify(m, log=log)
    if not state.get("dir"):
        state["dir"] = new_project_dir(src_name)
    state["raw"] = m
    glb = _derive(state, height, smooth_level, log)
    mm = state["mesh"]
    ntri = f"{len(mm.faces):,}".replace(",", " ")
    log(f"Modèle prêt : {ntri} triangles, {mm.extents[0]:.0f} × {mm.extents[1]:.0f} × "
        f"{mm.extents[2]:.0f} mm, lissage {int(smooth_level)}. Dossier : {state['dir']}")
    return glb


CUT_APPLE = "macOS (recommandé)"
CUT_ISNET = "IS-Net"


def _cut_method(label):
    return "isnet" if label == CUT_ISNET else "auto"


def do_cutout(image, cut_label, fill, state):
    """Détourage dès que la photo est déposée : on voit le résultat avant de lancer la 3D."""
    state = dict(state or {})
    if not image:
        state.pop("cutout", None)
        yield "", None, state
        return

    def work(log):
        pdir = new_project_dir(Path(image).stem)
        photo = pdir / ("photo" + Path(image).suffix.lower())
        shutil.copy(image, photo)
        out = pdir / "photo_detouree.png"
        cutout.cutout(str(photo), str(out), method=_cut_method(cut_label), fill=bool(fill), log=log)
        state.update(dir=pdir, cutout=str(out), cutout_src=image)
        log("Détourage prêt. Vérifie-le : s'il manque un morceau ou s'il reste du fond, "
            "dépose ta propre image PNG à fond transparent à la place de la photo.")
        return str(out)

    for txt, res, err in run_logged(work):
        yield txt, res, state


def do_generate(image, engine, resolution, smooth_level, height, cut_label, fill, state):
    state = dict(state or {})
    if not image:
        yield "Ajoute d'abord une photo.", None, state
        return

    def work(log):
        from PIL import Image
        if state.get("cutout_src") != image or not state.get("cutout"):
            pdir = new_project_dir(Path(image).stem)
            photo = pdir / ("photo" + Path(image).suffix.lower())
            shutil.copy(image, photo)
            out = pdir / "photo_detouree.png"
            cutout.cutout(str(photo), str(out), method=_cut_method(cut_label), fill=bool(fill), log=log)
            state.update(dir=pdir, cutout=str(out), cutout_src=image)
        pdir = state["dir"]
        rgba = Image.open(state["cutout"]).convert("RGBA")
        t0 = time.time()
        # un seul modèle d'IA en mémoire à la fois (16 Go se partagent vite)
        if engine != ENGINE_TRIPO:
            triposr_engine.unload()
        if engine != ENGINE_TRIPOSG:
            triposg_engine.unload()
        if engine == ENGINE_TRIPOSG:
            mesh = triposg_engine.generate(rgba, log=log)
            yup = True
        elif engine == ENGINE_TRELLIS:
            mesh = trellis_engine.generate(state["cutout"], pdir, log=log)
            yup = True
        elif engine == ENGINE_HI3D:
            mesh = fal_engine.generate(state["cutout"], paths.load_config().get("fal_key", ""), log=log)
            yup = True
        else:
            mesh = triposr_engine.generate(rgba, resolution=int(resolution), log=log)
            yup = False
        log(f"Génération terminée en {time.time() - t0:.0f} s.")
        return _prepare_model(log, mesh, state, height, smooth_level, Path(image).stem, yup)

    for txt, res, err in run_logged(work):
        yield txt, res, state


def do_import(file, height, smooth_level, state):
    state = dict(state or {})
    if not file:
        yield "Choisis un fichier 3D.", None, state
        return

    def work(log):
        state["dir"] = None
        mesh = meshprep.load_mesh(file)
        yup = Path(file).suffix.lower() in (".glb", ".gltf")
        return _prepare_model(log, mesh, state, height, smooth_level, Path(file).stem, yup)

    for txt, res, err in run_logged(work):
        yield txt, res, state


def do_rotate(axis, state, height, smooth_level):
    state = dict(state or {})
    if state.get("raw") is None:
        return None, state, "Pas encore de modèle."
    state["raw"] = meshprep.rotate(state["raw"], axis, 90)
    glb = _derive(state, height, smooth_level)
    return glb, state, f"Rotation de 90° autour de {axis.upper()} appliquée."


def do_reshape(height, smooth_level, state):
    state = dict(state or {})
    if state.get("raw") is None:
        return None, state, ""
    glb = _derive(state, height, smooth_level)
    e = state["mesh"].extents
    return glb, state, f"Taille : {e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} mm · lissage {int(smooth_level)}"


# ----------------------------------------------------------------------------- étape 2

def _parts_table(state):
    lab, n = state["labels"], state["n"]
    m = state["mesh"]
    area = np.bincount(lab, weights=m.area_faces, minlength=n)
    pct = 100 * area / area.sum()
    return [[i + 1, state["names"][i], state["colors"][i], f"{pct[i]:.0f} %"] for i in range(n)]


def _mean_colors(mesh, labels, n):
    vc = meshprep.vertex_colors(mesh)
    if vc is None:
        return None
    fc = vc[mesh.faces].mean(1)
    out = []
    for i in range(n):
        c = fc[labels == i].mean(0) if (labels == i).any() else np.array([158, 158, 158])
        out.append("#%02X%02X%02X" % tuple(int(x) for x in c))
    return out


def _seg_preview(state):
    glb = state["dir"] / "apercu_decoupe.glb"
    export.labels_preview_glb(str(glb), state["mesh"], state["labels"], state["colors"])
    return str(glb)


def do_segment(n_parts, mode, state):
    state = dict(state or {})
    if state.get("mesh") is None:
        yield "Commence par l'étape 1 (modèle 3D).", None, None, state
        return
    mode_key = "couleurs" if mode.startswith("Par couleurs") else "forme"

    def work(log):
        log(f"Analyse de la forme et recherche des meilleures coupes ({int(n_parts)} pièces)…")
        lab, n = segment.segment(state["mesh"], int(n_parts), mode=mode_key)
        cols = _mean_colors(state["mesh"], lab, n) if mode_key == "couleurs" else None
        state.update(labels=lab, n=n, parts=None,
                     names=[f"Pièce {i + 1}" for i in range(n)],
                     colors=cols or export.PALETTE[:n] + export.PALETTE[: max(0, n - len(export.PALETTE))])
        log(f"{n} pièces trouvées. Vérifie l'aperçu ; tu peux fusionner des pièces ou changer les couleurs.")
        return _seg_preview(state)

    for txt, res, err in run_logged(work):
        yield txt, res, (_parts_table(state) if res else None), state


def do_merge(text, state):
    state = dict(state or {})
    if state.get("labels") is None:
        return "Fais d'abord une découpe.", None, None, state
    groups = segment.parse_merge(text)
    if not groups:
        return "Écris les pièces à fusionner, par exemple : 2+5, 3+4", None, None, state
    old_colors = state["colors"]
    lab = segment.merge_labels(state["labels"], groups)
    n = int(lab.max()) + 1
    # on garde la couleur de la première pièce de chaque groupe
    keep = sorted({i for i in range(state["n"])} - {x - 1 for g in groups for x in g[1:]})
    state.update(labels=lab, n=n, parts=None,
                 names=[f"Pièce {i + 1}" for i in range(n)],
                 colors=[old_colors[i] for i in keep][:n])
    return f"Fusion effectuée : {n} pièces.", _seg_preview(state), _parts_table(state), state


def do_apply_table(table, state):
    state = dict(state or {})
    if state.get("labels") is None or table is None:
        return None, state
    rows = table.values.tolist() if hasattr(table, "values") else table
    for r in rows:
        try:
            i = int(r[0]) - 1
        except (ValueError, TypeError):
            continue
        if 0 <= i < state["n"]:
            state["names"][i] = str(r[1]).strip() or f"Pièce {i + 1}"
            state["colors"][i] = hex_ok(str(r[2]))
    state["parts"] = None
    return _seg_preview(state), state


# ----------------------------------------------------------------------------- étape 3

def do_build(pegs, clearance, peg_d, resolution, state):
    state = dict(state or {})
    if state.get("mesh") is None:
        yield "Commence par l'étape 1.", None, "", None, state
        return
    if state.get("labels") is None:
        lab = np.zeros(len(state["mesh"].faces), dtype=int)
        state.update(labels=lab, n=1, names=["Modèle"], colors=["#9E9E9E"])

    def work(log):
        mesh = state["mesh"]
        log("Préparation d'un solide étanche…")
        solid, mesh2 = meshprep.make_solid(mesh, log=log)
        labels = state["labels"]
        if mesh2 is not mesh:  # maillage réparé : on reporte la découpe
            from scipy.spatial import cKDTree
            _, idx = cKDTree(mesh.triangles_center).query(mesh2.triangles_center)
            labels = labels[idx]
        log("Découpe des pièces…")
        parts, report = split.split_model(
            solid, mesh2, labels, state["n"], state["names"], state["colors"],
            resolution=int(resolution), pegs=bool(pegs), clearance=float(clearance),
            peg_d_max=float(peg_d), log=log)
        pdir = state["dir"]
        names = [p.name for p in parts]
        colors = [p.color for p in parts]
        tms = [meshprep.manifold_to_trimesh(p.solid) for p in parts]
        flat = [split.lay_flat(p) for p in parts]
        plate, fits = split.plate_layout(flat)
        f_plate = pdir / "pieces_sur_plateau.3mf"
        f_multi = pdir / "modele_multicolore_un_tirage.3mf"
        f_stl = pdir / "pieces_STL.zip"
        export.write_3mf(str(f_plate), plate, names, colors, title="Pièces à assembler")
        export.write_3mf(str(f_multi), tms, names, colors, single_object=True, title="Modèle multicolore")
        export.write_stl_zip(str(f_stl), flat, names)
        glb = pdir / "apercu_eclate.glb"
        export.preview_glb(str(glb), split.exploded(tms), colors)
        md = ["### Résultat", ""]
        for p, t in zip(parts, tms):
            e = t.extents
            md.append(f"- **{p.name}** ({p.color}) : {p.volume / 1000:.1f} cm³, "
                      f"{e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} mm")
        if report:
            md += ["", "**Assemblage**", ""] + [f"- {r}" for r in report]
        if not fits:
            md += ["", "⚠️ Les pièces ne tiennent pas sur un seul plateau : dans Bambu Studio, "
                       "utilise « Organiser » ou répartis-les sur plusieurs plateaux."]
        md += ["", "**Fichiers**", "",
               f"- `{f_plate.name}` : pièces séparées, orientées et rangées, à imprimer puis assembler.",
               f"- `{f_multi.name}` : modèle monté d'un seul bloc, une partie par couleur "
               "(impression multicolore en un tirage avec l'AMS).",
               f"- `{f_stl.name}` : une pièce par fichier STL.", "",
               "Dans Bambu Studio, attribue un filament à chaque pièce (clic droit → Filament)."]
        state["parts"] = [str(f_plate), str(f_multi), str(f_stl)]
        log("Fichiers d'impression prêts ✔")
        return str(glb), "\n".join(md)

    for txt, res, err in run_logged(work):
        if res:
            yield txt, res[0], res[1], state["parts"], state
        else:
            yield txt, None, "", None, state


def open_folder(state):
    d = (state or {}).get("dir")
    if d:
        subprocess.run(["open", str(d)])
        return f"Dossier ouvert : {d}"
    return "Aucun projet en cours."


def open_bambu(state, which):
    files = (state or {}).get("parts")
    if not files:
        return "Prépare d'abord les fichiers d'impression."
    f = files[0] if which == "plateau" else files[1]
    for app in ("BambuStudio", "Bambu Studio"):
        r = subprocess.run(["open", "-a", app, f], capture_output=True)
        if r.returncode == 0:
            return f"Ouvert dans Bambu Studio : {Path(f).name}"
    subprocess.run(["open", f])
    return "Bambu Studio introuvable : fichier ouvert avec l'application par défaut."


# ----------------------------------------------------------------------------- réglages

def save_settings(key):
    cfg = paths.load_config()
    cfg["fal_key"] = (key or "").strip()
    paths.save_config(cfg)
    return "Réglages enregistrés.", gr.update(choices=engine_choices())


def check_update():
    if not (paths.APP_ROOT / ".git").exists():
        return "Installation sans Git : mise à jour manuelle."
    r = subprocess.run(["git", "-C", str(paths.APP_ROOT), "pull", "--ff-only"], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if "Already up to date" in out or "Déjà à jour" in out:
        return f"Photo3D est à jour (version {paths.version()})."
    if r.returncode == 0:
        return "Mise à jour téléchargée : ferme et relance Photo3D.\n" + out
    return "Mise à jour impossible :\n" + out


# ----------------------------------------------------------------------------- interface

CSS = """
.gradio-container {max-width: 1280px !important}
#titre h1 {margin-bottom: 0}
.journal textarea {font-family: ui-monospace, Menlo, monospace; font-size: 12px}
.damier img {background-color: #fff;
  background-image: linear-gradient(45deg,#ddd 25%,transparent 25%),linear-gradient(-45deg,#ddd 25%,transparent 25%),
  linear-gradient(45deg,transparent 75%,#ddd 75%),linear-gradient(-45deg,transparent 75%,#ddd 75%);
  background-size: 16px 16px; background-position: 0 0,0 8px,8px -8px,-8px 0}
"""


def build_ui():
    mem = mac_memory_gb()
    mem_txt = f"{mem:.0f} Go de mémoire" if mem else "mémoire inconnue"
    trellis_hint = ""
    if mem and mem < 24:
        trellis_hint = (f" · ton Mac a {mem:.0f} Go : TripoSR est le bon choix en local, "
                        "TRELLIS.2 demande 24 Go.")

    with gr.Blocks(title="Photo3D") as ui:
        state = gr.State({})
        gr.Markdown(f"# Photo3D\nDe la photo à la figurine imprimable en plusieurs couleurs · "
                    f"version {paths.version()} · {platform.machine()} · {mem_txt}{trellis_hint}",
                    elem_id="titre")

        with gr.Tab("1 · Modèle 3D"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        photo = gr.Image(type="filepath", label="Photo",
                                         height=260, image_mode=None, format="png")
                        detoured = gr.Image(type="filepath", label="Détourée",
                                            height=260, interactive=False, image_mode=None, format="png",
                                            elem_classes="damier")
                    with gr.Row():
                        cut_m = gr.Radio([CUT_APPLE, CUT_ISNET], value=CUT_APPLE, label="Détourage", scale=2)
                        fill_cb = gr.Checkbox(True, label="Boucher les trous", scale=1)
                    btn_recut = gr.Button("Refaire le détourage", size="sm")
                    gr.Markdown("Sujet entier, bien éclairé. Vérifie le détourage ; si besoin, dépose "
                                "directement un PNG à fond transparent.")
                    engine = gr.Radio(engine_choices(), value=ENGINE_TRIPOSG, label="Moteur")
                    reso = gr.Slider(192, 448, value=320, step=32, label="Finesse du maillage (TripoSR)")
                    btn_gen = gr.Button("Générer le modèle 3D", variant="primary")
                    gr.Markdown("**… ou importer un modèle existant**")
                    f_in = gr.File(label="STL, OBJ, GLB, PLY ou 3MF",
                                   file_types=[".stl", ".obj", ".glb", ".gltf", ".ply", ".3mf"])
                    btn_imp = gr.Button("Importer ce modèle")
                with gr.Column(scale=2):
                    view1 = gr.Model3D(label="Modèle", height=460, clear_color=[0.95, 0.95, 0.97, 1])
                    with gr.Row():
                        height = gr.Slider(20, 300, value=120, step=5, label="Hauteur à l'impression (mm)")
                        smooth_lvl = gr.Slider(0, 10, value=3, step=1,
                                               label="Lissage (efface l'effet « escalier »)")
                    with gr.Row():
                        rx = gr.Button("↻ 90° autour de X")
                        ry = gr.Button("↻ 90° autour de Y")
                        rz = gr.Button("↻ 90° autour de Z")
                    info1 = gr.Markdown()
                    log1 = gr.Textbox(label="Journal", lines=8, elem_classes="journal")

        with gr.Tab("2 · Découpe en pièces"):
            with gr.Row():
                with gr.Column(scale=1):
                    n_parts = gr.Slider(1, 12, value=5, step=1, label="Nombre de pièces")
                    mode = gr.Radio(["Par forme (coupe dans les creux : cou, bras, socle…)",
                                     "Par couleurs (modèle généré avec couleurs)"],
                                    value="Par forme (coupe dans les creux : cou, bras, socle…)",
                                    label="Méthode")
                    btn_seg = gr.Button("Découper automatiquement", variant="primary")
                    merge_txt = gr.Textbox(label="Fusionner des pièces", placeholder="ex. 2+5, 3+4")
                    btn_merge = gr.Button("Fusionner")
                    log2 = gr.Textbox(label="Journal", lines=6, elem_classes="journal")
                with gr.Column(scale=2):
                    view2 = gr.Model3D(label="Pièces", height=460, clear_color=[0.95, 0.95, 0.97, 1])
                    table = gr.Dataframe(headers=["Pièce", "Nom", "Couleur (#RRGGBB)", "Surface"],
                                         datatype=["number", "str", "str", "str"],
                                         interactive=True, label="Pièces (nom et couleur modifiables)")
                    btn_tab = gr.Button("Appliquer noms et couleurs")

        with gr.Tab("3 · Impression"):
            with gr.Row():
                with gr.Column(scale=1):
                    pegs = gr.Checkbox(True, label="Ajouter des tétons d'assemblage")
                    clr = gr.Slider(0.05, 0.40, value=0.15, step=0.05, label="Jeu des logements (mm, par côté)")
                    pegd = gr.Slider(3, 10, value=6, step=0.5, label="Diamètre maximal des tétons (mm)")
                    res3 = gr.Slider(100, 260, value=160, step=20,
                                     label="Précision des coupes (plus haut = plus fin, plus lent)")
                    btn_build = gr.Button("Préparer les fichiers d'impression", variant="primary")
                    with gr.Row():
                        b_dir = gr.Button("Ouvrir le dossier")
                        b_bp = gr.Button("Bambu Studio : pièces")
                        b_bm = gr.Button("Bambu Studio : multicolore")
                    msg3 = gr.Markdown()
                    log3 = gr.Textbox(label="Journal", lines=8, elem_classes="journal")
                with gr.Column(scale=2):
                    view3 = gr.Model3D(label="Vue éclatée", height=460, clear_color=[0.95, 0.95, 0.97, 1])
                    rep = gr.Markdown()
                    files = gr.File(label="Fichiers", file_count="multiple")

        with gr.Tab("Réglages"):
            gr.Markdown("**Hi3D (optionnel, payant)** : colle ta clé API fal.ai pour activer le moteur cloud.")
            key = gr.Textbox(type="password", label="Clé fal.ai", value=paths.load_config().get("fal_key", ""))
            btn_save = gr.Button("Enregistrer")
            gr.Markdown(
                f"**TRELLIS.2** : {'installé ✔' if trellis_engine.available() else 'non installé'} "
                "(installation : `tools/install_trellis.command`, ~15 Go, 24 Go de mémoire conseillés).\n\n"
                f"Projets enregistrés dans `{paths.PROJECTS_DIR}`.")
            btn_upd = gr.Button("Vérifier les mises à jour")
            msg_set = gr.Markdown()

        # événements
        photo.upload(do_cutout, [photo, cut_m, fill_cb, state], [log1, detoured, state])
        photo.clear(do_cutout, [photo, cut_m, fill_cb, state], [log1, detoured, state])
        btn_recut.click(do_cutout, [photo, cut_m, fill_cb, state], [log1, detoured, state])
        btn_gen.click(do_generate, [photo, engine, reso, smooth_lvl, height, cut_m, fill_cb, state],
                      [log1, view1, state])
        btn_imp.click(do_import, [f_in, height, smooth_lvl, state], [log1, view1, state])
        rx.click(lambda s, h, l: do_rotate("x", s, h, l), [state, height, smooth_lvl], [view1, state, info1])
        ry.click(lambda s, h, l: do_rotate("y", s, h, l), [state, height, smooth_lvl], [view1, state, info1])
        rz.click(lambda s, h, l: do_rotate("z", s, h, l), [state, height, smooth_lvl], [view1, state, info1])
        height.release(do_reshape, [height, smooth_lvl, state], [view1, state, info1])
        smooth_lvl.release(do_reshape, [height, smooth_lvl, state], [view1, state, info1])
        btn_seg.click(do_segment, [n_parts, mode, state], [log2, view2, table, state])
        btn_merge.click(do_merge, [merge_txt, state], [log2, view2, table, state])
        btn_tab.click(do_apply_table, [table, state], [view2, state])
        btn_build.click(do_build, [pegs, clr, pegd, res3, state], [log3, view3, rep, files, state])
        b_dir.click(open_folder, [state], [msg3])
        b_bp.click(lambda s: open_bambu(s, "plateau"), [state], [msg3])
        b_bm.click(lambda s: open_bambu(s, "multi"), [state], [msg3])
        btn_save.click(save_settings, [key], [msg_set, engine])
        btn_upd.click(check_update, [], [msg_set])
    return ui


def main():
    import socket
    paths.PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    ui = build_ui()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ui.queue().launch(server_name="127.0.0.1", server_port=port, inbrowser=False,
                      prevent_thread_lock=True, footer_links=[],
                      allowed_paths=[str(paths.PROJECTS_DIR)],
                      theme=gr.themes.Soft(primary_hue="indigo"), css=CSS)
    url = f"http://127.0.0.1:{port}"
    try:
        import webview
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window("Photo3D", url, width=1360, height=900, min_size=(1000, 700))
        webview.start()
    except Exception as e:  # repli : navigateur par défaut
        print("Fenêtre native indisponible, ouverture dans le navigateur :", e)
        import webbrowser
        webbrowser.open(url)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    ui.close()


if __name__ == "__main__":
    main()

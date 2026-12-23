#!/bin/bash
# Installation de Photo3D (Mac Apple Silicon)
cd "$(dirname "$0")" || exit 1
APP_DIR="$(pwd)"
clear
echo "=============================================="
echo "        Installation de Photo3D"
echo "=============================================="
echo
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Ce Mac n'a pas de puce Apple Silicon (M1, M2, M3, M4) : installation impossible."
  read -n1 -p "Appuie sur une touche pour fermer…"; exit 1
fi
MEM=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "Mac Apple Silicon détecté, ${MEM} Go de mémoire."
echo "Dossier d'installation : $APP_DIR"
echo

set -e
[ -d .git ] && git config core.fileMode false
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "→ Installation de uv (gestionnaire Python léger)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "→ Environnement Python 3.11…"
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv

echo "→ Dépendances (quelques minutes, environ 2 Go)…"
uv pip install --python .venv/bin/python -r requirements.lock

echo "→ Téléchargement des modèles d'IA (une seule fois)…"
.venv/bin/python -m photo3d.prefetch

echo "→ Création de l'application Photo3D…"
bash tools/make_app.sh "$APP_DIR"

echo
echo "=============================================="
echo "  Installation terminée !"
echo "  Photo3D est dans ton dossier Applications (de ta session)."
echo "=============================================="
open "$HOME/Applications/Photo3D.app"
read -n1 -p "Appuie sur une touche pour fermer cette fenêtre…"

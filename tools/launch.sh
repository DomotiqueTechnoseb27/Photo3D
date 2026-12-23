#!/bin/bash
# Lance Photo3D. Si l'installation vient de GitHub, récupère d'abord la dernière version.
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export GRADIO_ANALYTICS_ENABLED=False
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ -d .git ]; then
  OLD_REQ=$(shasum requirements.lock 2>/dev/null)
  echo "[$(date '+%F %T')] Recherche de mise à jour…"
  # les droits d'exécution ajoutés à l'installation ne doivent pas bloquer les mises à jour
  git config core.fileMode false
  if ! GIT_TERMINAL_PROMPT=0 git pull --ff-only -q 2>&1; then
    # dossier d'application géré par Photo3D : on se réaligne sur la version publiée
    # (les projets de l'utilisateur sont dans ~/Documents/Photo3D, jamais touchés)
    if GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>&1; then
      git reset -q --hard origin/main && echo "Mise à jour forcée sur la version publiée."
    else
      echo "Pas de mise à jour (hors ligne ?)"
    fi
  fi
  NEW_REQ=$(shasum requirements.lock 2>/dev/null)
  if [ "$OLD_REQ" != "$NEW_REQ" ] && command -v uv >/dev/null 2>&1; then
    echo "Nouvelles dépendances, installation…"
    uv pip install --python .venv/bin/python -r requirements.lock -q
    echo "Téléchargement des nouveaux modèles d'IA (une seule fois)…"
    osascript -e 'display notification "Mise à jour : téléchargement des nouveaux modèles d’IA, patiente quelques minutes…" with title "Photo3D"' 2>/dev/null
    .venv/bin/python -m photo3d.prefetch
  fi
fi
exec "$APP_DIR/.venv/bin/python" -m photo3d

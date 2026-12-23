#!/bin/bash
# Installation en une ligne :
#   curl -fsSL https://raw.githubusercontent.com/DomotiqueTechnoseb27/Photo3D/main/get.sh | bash
set -e
DEST="$HOME/Photo3D"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" config core.fileMode false
  git -C "$DEST" pull --ff-only || { git -C "$DEST" fetch origin && git -C "$DEST" reset --hard origin/main; }
else
  git clone https://github.com/DomotiqueTechnoseb27/Photo3D.git "$DEST"
  git -C "$DEST" config core.fileMode false
fi
bash "$DEST/install.command" < /dev/tty

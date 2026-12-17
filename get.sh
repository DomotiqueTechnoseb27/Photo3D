#!/bin/bash
# Installation en une ligne :
#   curl -fsSL https://raw.githubusercontent.com/DomotiqueTechnoseb27/Photo3D/main/get.sh | bash
set -e
DEST="$HOME/Photo3D"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" pull --ff-only
else
  git clone https://github.com/DomotiqueTechnoseb27/Photo3D.git "$DEST"
fi
bash "$DEST/install.command" < /dev/tty

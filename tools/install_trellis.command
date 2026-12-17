#!/bin/bash
# Installation optionnelle du moteur TRELLIS.2 (Microsoft, MIT) pour Apple Silicon.
cd "$(dirname "$0")/.." || exit 1
clear
MEM=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "=== Moteur TRELLIS.2 (haute qualité) ==="
echo "Ton Mac : ${MEM} Go de mémoire. Recommandé : 24 Go ou plus. Espace disque : ~15 Go."
if [ "$MEM" -lt 24 ]; then
  echo
  echo "⚠️  Avec ${MEM} Go, TRELLIS.2 risque d'être très lent ou de ne pas aboutir."
  read -p "Continuer quand même ? (o/N) " R; [[ "$R" == "o" || "$R" == "O" ]] || exit 0
fi
echo
echo "Étape 1 : compte Hugging Face (gratuit) et accès à deux modèles protégés."
echo "Les pages vont s'ouvrir : connecte-toi et clique sur « Agree / Request access » sur chacune."
open "https://huggingface.co/join"
open "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m"
open "https://huggingface.co/briaai/RMBG-2.0"
read -p "Quand c'est fait, appuie sur Entrée…"
set -e
export PATH="$HOME/.local/bin:$PATH"
mkdir -p engines_ext && cd engines_ext
[ -d trellis-mac ] || git clone https://github.com/shivampkumar/trellis-mac.git
cd trellis-mac
xcodebuild -downloadComponent MetalToolchain 2>/dev/null || echo "(Toolchain Metal non installée : version un peu plus lente)"
bash setup.sh
echo
echo "Étape 2 : connexion Hugging Face (colle un jeton « Read » créé sur https://huggingface.co/settings/tokens)"
.venv/bin/hf auth login
echo
echo "TRELLIS.2 est installé. Relance Photo3D : le moteur apparaît dans la liste."
read -n1 -p "Appuie sur une touche pour fermer…"

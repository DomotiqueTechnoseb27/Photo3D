"""Télécharge une fois pour toutes les poids des modèles d'IA utilisés en local."""
import sys

from huggingface_hub import hf_hub_download, snapshot_download

print("  • Détourage IS-Net (≈170 Mo)…", flush=True)
import rembg  # noqa: E402
rembg.new_session("isnet-general-use")
print("  • TripoSR (≈1,7 Go)…", flush=True)
hf_hub_download("stabilityai/TripoSR", "config.yaml")
hf_hub_download("stabilityai/TripoSR", "model.ckpt")
hf_hub_download("facebook/dino-vitb16", "config.json")
print("  • TripoSG (≈6 Go)…", flush=True)
try:
    snapshot_download("VAST-AI/TripoSG")
except Exception as e:  # pas bloquant : sera retenté au premier usage
    print("    TripoSG non téléchargé pour l'instant :", e, file=sys.stderr)
print("  Modèles prêts.", flush=True)

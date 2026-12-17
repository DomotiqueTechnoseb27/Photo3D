"""Télécharge une fois pour toutes les poids des modèles d'IA utilisés en local."""
from huggingface_hub import hf_hub_download

print("  • TripoSR (≈1,7 Go)…", flush=True)
hf_hub_download("stabilityai/TripoSR", "config.yaml")
hf_hub_download("stabilityai/TripoSR", "model.ckpt")
hf_hub_download("facebook/dino-vitb16", "config.json")
print("  • Détourage automatique (rembg)…", flush=True)
import rembg  # noqa: E402
rembg.new_session()
print("  Modèles prêts.", flush=True)

# Photo3D

De la photo à la figurine imprimable en plusieurs couleurs, sur Mac Apple Silicon.

1. **Modèle 3D** : la photo est détourée automatiquement (IS-Net, aperçu à l'écran, ou ton propre
   PNG transparent), puis transformée en 3D : TripoSG en local (forme très détaillée, recommandé
   pour imprimer), TripoSR en local (rapide, avec couleurs), TRELLIS.2 ou Hi3D en option.
   Curseur de lissage pour effacer l'effet « escalier ». Import d'un STL / OBJ / GLB / PLY / 3MF possible.
2. **Découpe en pièces** : l'application coupe le modèle là où c'est naturel (cou, bras, socle…)
   ou par zones de couleur. Tu choisis le nombre de pièces, tu peux en fusionner et changer les couleurs.
3. **Impression** : pièces solides et étanches, tétons d'assemblage avec jeu réglable,
   export 3MF pour Bambu Studio (pièces rangées sur le plateau, ou modèle monté multicolore) et STL.

## Installation

Ouvre le Terminal et colle cette ligne :

```bash
curl -fsSL https://raw.githubusercontent.com/DomotiqueTechnoseb27/Photo3D/main/get.sh | bash
```

Le dossier est installé dans `~/Photo3D` (environ 4 Go avec les modèles d'IA). L'application
**Photo3D** apparaît ensuite dans le dossier `Applications` de ta session (`~/Applications`).

**Mises à jour automatiques** : à chaque lancement, Photo3D récupère la dernière version sur GitHub
(et installe les nouvelles dépendances si besoin). Bouton manuel dans l'onglet Réglages.

Projets enregistrés dans `~/Documents/Photo3D`. Journal : `~/Library/Logs/Photo3D.log`.

### Moteur haute qualité (optionnel)

`tools/install_trellis.command` installe TRELLIS.2 (Microsoft). Il faut 24 Go de mémoire,
environ 15 Go d'espace disque et un compte Hugging Face gratuit.

## Conseils pour de bons résultats

- Photo nette, sujet entier, bien éclairé, sur un fond simple, vu de trois quarts.
- Pour l'assemblage : 4 à 6 pièces suffisent en général. Les tétons sont placés automatiquement ;
  les jonctions trop fines (doigts, antennes…) sont signalées « à coller ».
- Jeu de 0,15 mm par côté pour un emboîtement ferme, 0,2 à 0,25 mm pour un emboîtement facile.
- Dans Bambu Studio : attribue un filament par pièce, puis « Orientation automatique » si besoin.

## Licences

- Code Photo3D : usage personnel de Sébastien (Domotique Technoseb27).
- TripoSR (Stability AI & Tripo AI) : MIT, inclus dans `photo3d/vendor/tsr`.
- TripoSG (VAST-AI) : MIT, inclus dans `photo3d/vendor/triposg` (adaptation Apple Silicon de rbourgeat).
- IS-Net (détourage, via rembg) : Apache 2.0.
- TRELLIS.2 (Microsoft) : MIT ; portage Mac « trellis-mac » : MIT. Ses dépendances DINOv3 (licence Meta)
  et RMBG-2.0 (CC BY-NC, non commercial) ont leurs propres conditions.
- Hunyuan3D et Hunyuan3D-Part (Tencent) ne sont **pas** utilisés : leur licence exclut l'Union européenne.

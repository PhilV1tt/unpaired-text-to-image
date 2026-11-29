# Générer une image à partir d'un texte sans paires annotées

Projet Gen AI

## Rendu C2 (cadrage)

- Note de cadrage : [docs/02_cadrage_metier_roi_architecture.pdf](docs/02_cadrage_metier_roi_architecture.pdf) (source LaTeX : `docs/02_cadrage_metier_roi_architecture.tex`)
- Hypothèses financières : [docs/02_hypotheses_roi.csv](docs/02_hypotheses_roi.csv) et seuils de rentabilité : [docs/02_seuils_roi.csv](docs/02_seuils_roi.csv), produits par `docs/roi.py` (`cd docs && uv run roi.py`)

## Résultats

- Démarche expérimentale, ce qui a marché et ce qui a échoué : [docs/03_demarche_experimentale.md](docs/03_demarche_experimentale.md)

## Environnement

```
uv sync
uv run ruff check .
uv run pytest
```

## Code

Un fichier par brique de l'architecture, à la racine :

| Fichier | Rôle |
|---|---|
| `configurations.py` | les 648 configurations, leur index et leur fiche canonique |
| `geometry.py` | embedding one-hot théorique et matrice de distances |
| `dataset.py` | chargement de MPI3D-real, vues, configurations retirées pour le test |
| `paraphrases.py` | grammaire de paraphrases des fiches, vocabulaire |
| `neighbours.py` | voisinage entre configurations : graphe par facteur, noyau des paires positives, embedding spectral théorique |
| `text_jepa.py`, `image_jepa.py` | les deux encodeurs JEPA |
| `alignment.py` | alignement sans paires avec ancres, audit des symétries |
| `mapping.py` | carte de l'espace texte vers l'espace image, ajustée sur les paires trouvées |
| `control.py` | contrôle avant la diffusion : deux seeds du JEPA texte donnent le même embedding |
| `diffusion.py` | DDPM conditionné, guidance sans classifieur |
| `generate.py` | génération de bout en bout des fiches de test, contrôle par le classifieur |
| `classifier.py` | classifieur d'attributs (contrôle auto, baseline E1) |
| `storage.py`, `api.py`, `app.py` | stockage, API FastAPI, interface Streamlit |

Entraînements, sur un Spark, dans cet ordre :

```
uv run python text_jepa.py
uv run python image_jepa.py
uv run python diffusion.py
uv run python classifier.py
```

Contrôle des deux seeds du JEPA texte, avant la diffusion :

```
uv run python text_jepa.py --seed 0 --out checkpoints/text_jepa_0.pt
uv run python text_jepa.py --seed 1 --out checkpoints/text_jepa_1.pt
uv run python control.py checkpoints/text_jepa_0.pt checkpoints/text_jepa_1.pt
```

Génération des fiches de test, une fois les quatre modèles entraînés :

```
uv run python generate.py --text checkpoints/text_jepa_1.pt --out checkpoints/generated.npz
```

Classifieur avec les images générées (E2) :

```
uv run python classifier.py --generated checkpoints/generated.npz --out checkpoints/classifier_e2.pt
```

Interface : `uv run uvicorn api:app --port 8000` puis `uv run streamlit run app.py`.

Les jeux de données, les checkpoints ne sont pas dans le repo (voir `data/MANIFEST.md`). L'entraînement tourne sur deux DGX Sparks. 

# Classement de CV par offre

Ce projet compare un classement aléatoire, TF-IDF, MiniLM multilingue et une fusion des deux scores globaux. Chaque offre est comparée à tous les CV.

## Lancer le benchmark

1. Installer Python 3.10 et uv, puis exécuter `uv sync --locked` à la racine du projet.
2. Placer les données locales dans les dossiers ci-dessous. Utiliser exactement le même nom de discipline des deux côtés.
3. Ouvrir [notebooks/05_benchmark.ipynb](notebooks/05_benchmark.ipynb) dans un éditeur compatible Jupyter et choisir le noyau Python de `.venv`.
4. Redémarrer le noyau et exécuter toutes les cellules dans l’ordre. Enregistrer le notebook pour conserver les résultats.

```text
data/
  resums/<discipline>/*.pdf
  offers/<discipline>/*.txt
```

Le premier chargement de MiniLM nécessite une connexion Internet si le modèle est absent du cache. Le benchmark fonctionne indépendamment des autres notebooks et du projet de référence local `embedding/`.

## Organisation

| Fichier | Rôle |
| --- | --- |
| [src/parser.py](src/parser.py) | Extraction avec PyMuPDF, nettoyage et segmentation |
| [src/embeddings.py](src/embeddings.py) | Encodage MiniLM et découpage des textes longs |
| [src/scoring.py](src/scoring.py) | Chargement, scores globaux, pondération et fusion hybride |
| [src/evaluation.py](src/evaluation.py) | Classements et métriques |
| [src/reporting.py](src/reporting.py) | Exports CSV et graphiques |
| [notebooks/01_preprocessing.ipynb](notebooks/01_preprocessing.ipynb) | Contrôle des sections et des tentatives OCR |
| [notebooks/02_random.ipynb](notebooks/02_random.ipynb) | Tirage reproductible et espérance théorique |
| [notebooks/03_tfidf.ipynb](notebooks/03_tfidf.ipynb) | Classement lexical |
| [notebooks/04_embeddings.ipynb](notebooks/04_embeddings.ipynb) | Classement sémantique |
| [notebooks/05_benchmark.ipynb](notebooks/05_benchmark.ipynb) | Comparaison sur le même corpus |

Les anciens notebooks sont conservés localement dans `data/notebook_archive/`. Le benchmark utilise directement `src/parser.py`. Pour les PDF scannés, le secours OCR nécessite Tesseract, les langues française et anglaise, Pillow et pytesseract, à installer séparément.

## Résultats

Le notebook 05 écrit dans [results/](results/) dès la cellule d’export. Les CSV contiennent des proportions entre 0 et 1 sauf les écarts en points de pourcentage.

- `summary.csv`, `by_discipline.csv`, `by_offer.csv` et `comparison.png` présentent les résultats complets après exécution.
- `tfidf_weighted.csv` compare la pondération lexicale au hasard théorique.
- `gains.csv`, `gains.png` et `gains_by_discipline.png` comparent MiniLM et la fusion au TF-IDF correspondant.

Les premiers exports proviennent des deux tableaux par offre conservés dans le notebook original. Les écarts sont arrondis à deux décimales. Une nouvelle exécution remplace les exports avec les valeurs recalculées.

## Interpréter les résultats

La pertinence est estimée à partir de la discipline du dossier. La précision à cinq mesure la proportion de CV de la même discipline parmi les cinq premiers. La MAP est la moyenne des précisions moyennes par offre. Ces mesures ne suffisent pas à établir l’adéquation individuelle au poste.

Le score global utilise les quatre sections concaténées. Le score pondéré combine l’expérience (50 %), les compétences (30 %) et la formation (20 %), avec renormalisation selon les sections disponibles dans l’offre. La fusion hybride donne le même poids aux scores globaux TF-IDF et MiniLM après normalisation min-max par offre.

## Confidentialité

Git ignore les données locales. Les sorties des notebooks peuvent toutefois contenir des noms et des extraits de CV. Vérifier les cellules, leurs sorties et les versions préparées dans Git avant tout partage.

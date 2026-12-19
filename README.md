# Classement de CV par offre

Ce projet compare un classement aléatoire, TF-IDF, MiniLM multilingue et une fusion des deux scores globaux. Chaque offre est comparée à tous les CV.

## Résultats du benchmark

Sur **131 CV et 15 offres** répartis en quatre disciplines, **MiniLM global** obtient la meilleure précision moyenne sur l’ensemble du classement (MAP) et la meilleure précision parmi les cinq premiers CV (P@5). **TF-IDF global** arrive en tête si l’on regarde uniquement le premier CV (P@1).

Un CV est considéré comme pertinent s’il appartient à la même discipline que l’offre. Ce critère mesure la capacité à retrouver des profils du bon domaine. Il ne permet pas de vérifier que chaque candidat satisfait aux exigences du poste.

### Comparaison globale

![MAP et précision à cinq pour les treize variantes évaluées, classées par MAP décroissante](results/comparison.png)

| Méthode | P@1 | P@5 | MAP |
| --- | ---: | ---: | ---: |
| MiniLM global | 53,33 % | **65,33 %** | **59,46 %** |
| Hybride global | 60,00 % | 58,67 % | 57,43 % |
| MiniLM pondéré | 46,67 % | 60,00 % | 56,40 % |
| TF-IDF global | **66,67 %** | 56,00 % | 51,55 % |
| TF-IDF pondéré | 53,33 % | 53,33 % | 48,24 % |
| Aléatoire (espérance) | 25,65 % | 25,65 % | 28,20 % |

Sur les 75 places disponibles dans les cinq premiers résultats des 15 offres, MiniLM global retrouve **49 CV de la discipline recherchée**, contre **42 pour TF-IDF global**. Un même CV peut apparaître pour plusieurs offres.

### Écarts par discipline

![Gains de MAP par discipline pour MiniLM global, MiniLM pondéré et la fusion hybride par rapport à leurs références TF-IDF](results/gains_by_discipline.png)

Chaque variante est comparée au TF-IDF de même structure. MiniLM global progresse dans les quatre disciplines. Pour la variante pondérée, l’écart varie de **+30,84 points en intelligence artificielle** à **−6,49 points en mécanique**. Chaque discipline ne compte que trois ou quatre offres, ce qui limite la portée de ces résultats.

### Écarts par offre

![Écart de précision moyenne entre chaque méthode et sa référence TF-IDF pour chacune des quinze offres](results/gains.png)

La fusion hybride dépasse TF-IDF global sur **13 offres sur 15**, contre **10 sur 15** pour MiniLM global. MiniLM global conserve le gain moyen le plus élevé des deux, avec **+7,91 points** de MAP contre **+5,89 points** pour la fusion.

[Synthèse des 13 variantes](results/summary.csv) · [Résultats par discipline](results/by_discipline.csv) · [Résultats par offre](results/by_offer.csv) · [Écarts en points](results/gains.csv)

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

## Méthode et exports

La P@5 mesure la proportion de CV de la même discipline parmi les cinq premiers. La MAP est la moyenne des précisions moyennes (AP) des 15 offres, chaque offre ayant le même poids.

Le score global utilise les quatre sections concaténées. Le score pondéré combine l’expérience (50 %), les compétences (30 %) et la formation (20 %), avec renormalisation selon les sections disponibles dans l’offre. La fusion hybride donne le même poids aux scores globaux TF-IDF et MiniLM après normalisation min-max par offre.

La cellule d’export du notebook 05 remplace les graphiques et les CSV dans [results/](results/). Les scores sont exprimés entre 0 et 1 et les écarts en points de pourcentage. Après une nouvelle exécution, mettre à jour les chiffres du README si les résultats changent.

## Confidentialité

Git ignore les données locales. Les sorties des notebooks peuvent toutefois contenir des noms et des extraits de CV. Vérifier les cellules, leurs sorties et les versions préparées dans Git avant tout partage.

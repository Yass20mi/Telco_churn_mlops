# TP02 — Du modèle qui marche au pipeline réutilisable

## Commandes (depuis la racine du projet)
```bash
uv sync --locked                              # environnement
uv run python scripts/first_model.py          # étape 1 : 2 features + baseline
uv run python scripts/pipeline_step2.py       # étape 2 : pipeline complet (1 seul fit)
uv run python -m telco_churn.training         # étapes 3-4 : comparaison + sauvegarde
uv run python -m telco_churn.prediction       # étape 4 : rechargement, NOUVEAU processus, sans fit
uv run python scripts/checks.py               # étape 5 : vérifications
```

## Tâche et données
- Classe positive : `Churn = Yes` → 1. `customerID` et `Churn` ne sont jamais des features.
- Split stratifié 60/20/20, seed 42 : 4 225 / 1 409 / 1 409 clients.
  Allocation des clients : `reports/split_allocation.csv`. Le **test est réservé**.
- Features : numériques `tenure`, `MonthlyCharges`, `TotalCharges` ;
  catégorielles `Contract`, `InternetService`, `PaymentMethod`.

## Étape 1 — premier modèle (tenure, MonthlyCharges), validation
| Modèle | Accuracy | Confusion matrix [[TN, FP], [FN, TP]], labels=[0, 1] |
|---|---:|---|
| Baseline (classe majoritaire) | 0.735 | [[1035, 0], [374, 0]] — aucun churner détecté |
| Régression logistique | 0.783 | [[950, 85], [221, 153]] |

L'accuracy est trompeuse : la baseline atteint 73,5 % sans détecter un seul churner.

## Étape 2 — pipeline
- Parsing explicite (sans état) : `TotalCharges` vide/espaces → NaN (11 lignes) ;
  texte non numérique → erreur.
- Numérique : `SimpleImputer(median)` + `StandardScaler`.
- Catégoriel : `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`
  → une catégorie inconnue à l'inférence est ignorée (toutes ses colonnes à 0).
- Un seul `fit` sur le train entraîne preprocessing + classifieur.

## Étape 3 — comparaison (validation, seuil 0.5)
Métrique principale choisie **avant** la comparaison : **average precision** (scores continus de
la classe 1) — adaptée aux classes déséquilibrées (26,5 % de churn) et au classement des clients.

| Modèle | AP | Precision | Recall | F1 | Accuracy | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| random_forest (200 arbres, depth 8) | **0.670** | 0.661 | 0.505 | 0.573 | 0.800 | ~0.9 |
| logistic_regression | 0.648 | 0.664 | 0.529 | 0.589 | 0.804 | ~0.05 |
| decision_tree (depth 5) | 0.603 | 0.630 | 0.602 | 0.616 | 0.801 | ~0.04 |
| baseline_most_frequent | 0.265 | 0 | 0 | 0 | 0.735 | — |

Table complète : `reports/model_comparison.csv`.

**Décision :** random forest, selon la règle fixée (AP maximale en validation). L'écart avec la
régression logistique (+0,02 AP) est faible, sur un seul split : la logistique, plus simple et
plus rapide, serait un choix défendable si l'interprétabilité ou le coût comptent davantage.
Les meilleurs scores vs l'étape 1 viennent aussi du changement de features, pas seulement de
l'algorithme.

## Étape 4 — artifact
- `models/pipeline.joblib` : preprocessing + classifieur **entraînés ensemble** (artifact de confiance).
- `models/pipeline_metadata.json` : hash source, seed, allocation, features, preprocessing,
  paramètres, métriques, seuil, classe positive, commit Git, versions.
- Rechargement dans un nouveau processus, sans `fit` : écart max des probabilités ~1e-16
  (tolérance 1e-9), classes identiques.

## Étape 5 — vérifications (`scripts/checks.py`)
- customerID disjoints entre train / validation / test.
- Médianes de l'imputer = médianes du train [29.0, 70.55, 1373.625]
  (≠ dataset complet [29.0, 70.35, 1397.475]) → pas de fuite.
- `predict` ne modifie pas ces statistiques.
- NaN numérique et catégorie inconnue → probabilités valides (politique documentée ; cela ne
  prouve pas que la prédiction est fiable pour ces cas).
- Feature obligatoire manquante → `ValueError` visible.
- Texte non numérique → erreur au parsing.

## Limites
- Un seul split : pas de preuve statistique qu'un modèle est meilleur.
- Probabilités non calibrées : 0,8 n'est pas forcément un risque réel de 80 %.
- Le test n'a pas encore été utilisé (réservé à l'évaluation finale).

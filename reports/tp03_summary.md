# TP03 — Suivi, comparaison et récupération des expériences avec MLflow

## Commandes (racine du projet)
```bash
uv add "mlflow>=3,<4"
# Terminal 1 (laisser tourner) :
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
# Terminal 2 :
uv run python -m telco_churn.tracking          # 3 runs + registry + alias
uv run python -m telco_churn.mlflow_inference  # NOUVEAU processus, chargement par alias, sans fit
```
UI : http://127.0.0.1:5000 — expérience `telco-churn-tp03`.

## Ce qui est enregistré par run
| Catégorie | Contenu |
|---|---|
| Paramètres | model_type, hyperparamètres, random_state (seed split), threshold |
| Métriques | val_average_precision, val_precision, val_recall, val_f1, val_accuracy |
| Tags | git_commit, data_sha256 (SHA-256 du CSV original) |
| Artifacts | validation_confusion_matrix.csv (labels=[0,1]), provenance.json |
| Datasets | telco_train (context=training), telco_validation (context=validation) |
| Modèle | pipeline complet (preprocessing + classifieur) via `mlflow.sklearn.log_model` |

## Comparaison (validation, même split, mêmes 6 features, seuil 0.5)
Table générée : `reports/tp03_runs.csv`.

| Run ID | Candidat | Val AP | Val recall | Val F1 | Décision |
|---|---|---:|---:|---:|---|
| [À COMPLÉTER depuis tp03_runs.csv] | random_forest (200, depth 8) | 0.670 | 0.505 | 0.573 | Sélectionné |
| … | logistic_regression | 0.648 | 0.529 | 0.589 | Non retenu |
| … | decision_tree (depth 5) | 0.603 | 0.602 | 0.616 | Non retenu |

Sélection : règle fixée avant la comparaison (AP maximale en validation). L'écart avec la
régression logistique est faible et mesuré sur un seul split ; ce n'est pas une preuve
statistique. Le test reste réservé.

## Identifiants de handover (voir `reports/tp03_handover.json`)
| Identifiant | Valeur | Question |
|---|---|---|
| Run ID | [À COMPLÉTER] | Quelle exécution a produit le résultat ? |
| Logged model URI | [À COMPLÉTER] | Quel artifact charger ? |
| Registered name + version | telco-churn v[À COMPLÉTER] | Quelle version du modèle géré ? |
| Alias | candidate | Quelle version joue ce rôle actuellement ? |
| Git commit | [À COMPLÉTER] | Quel code ? |
| Data SHA-256 | 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91 | Quelles données ? |

## Rechargement
`models:/telco-churn@candidate` chargé dans un nouveau processus, sans `fit` : classes
identiques, écart max des probabilités ≈ 1e-16 (tolérance 1e-9). Un nouveau processus prouve
que l'artifact et l'environnement suffisent, sans état caché du notebook d'entraînement.
Un objet déjà chargé ne change pas si l'alias pointe plus tard vers une autre version : il faut
recharger.

## Redémarrage et limites
- Après arrêt/redémarrage du serveur (même dossier, mêmes options) : [À COMPLÉTER — runs,
  version et alias toujours présents, inférence OK].
- `mlflow.db` conserve les métadonnées (runs, paramètres, métriques, tags, registry) ;
  `mlartifacts/` conserve les fichiers (modèles, matrices). Base sans artifacts : on voit les
  runs mais on ne peut plus charger le modèle. Artifacts sans base : fichiers présents mais plus
  de runs, versions ni alias pour les retrouver.
- Un collègue sur une autre machine doit obtenir séparément : la base, les artifacts, le CSV
  (vérifié par hash), le code au bon commit et l'environnement (`uv sync --locked`).
- Captures à joindre : comparaison des 3 runs, run sélectionné (params, métriques, datasets),
  registry `telco-churn` avec l'alias `candidate`.

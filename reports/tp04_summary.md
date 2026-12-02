# TP04 — Tests et qualité du code

## Commandes
```bash
uv add --dev pytest pytest-cov ruff pre-commit
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=telco_churn --cov-report=term-missing --cov-report=xml:coverage.xml
uv run pre-commit install
uv run pre-commit run --all-files
```

## Contrat d'entrée/sortie
- Les 6 features TP02 sont obligatoires ; `Churn` et `customerID` ne sont pas des entrées.
- Numériques : vide/espaces → NaN (imputé) ; texte non numérique → erreur.
- Catégorie inconnue : ignorée (`handle_unknown="ignore"`).
- Un lot non vide → une probabilité par client, classes ordonnées [0, 1].
- Sauvegarde/rechargement : mêmes prédictions.

## Tests (données synthétiques, 16 clients, < 1 s, sans CSV ni MLflow)
| Test | Défaut réel détecté |
|---|---|
| A `test_missing_required_feature_is_rejected` | Colonne manquante → prédiction fausse en silence |
| B `test_missing_numeric_and_unknown_category_follow_policy` | NaN ou catégorie inconnue qui fait planter l'inférence |
| C `test_probability_contract` | Mauvaise forme, valeurs hors [0,1], mauvaise colonne positive |
| D `test_reload_preserves_predictions` | Artifact incomplet (ex. classifieur seul) |
| `test_whitespace_becomes_missing_but_text_is_rejected` | Texte invalide transformé en NaN en silence |

Prédire sur une catégorie inconnue ne prouve pas que la prédiction est juste : cela prouve
seulement que la politique documentée est appliquée.

## Régression démontrée
Changement : `OneHotEncoder(handle_unknown="ignore")` → `"error"` dans `telco_churn/pipeline.py`.
Résultat : `test_missing_numeric_and_unknown_category_follow_policy` ÉCHOUE (ValueError :
catégorie inconnue). Réparation : retour à `"ignore"` → 5 tests passent.
[À COMPLÉTER : coller le traceback et le résultat après réparation]

## Ruff
Règles : `E4, E7, E9, F, I` (erreurs de syntaxe/instructions, imports inutilisés, tri des
imports) ; périmètre : `telco_churn/`, `scripts/`, `tests/`. Résultat : [À COMPLÉTER].

## Coverage
[À COMPLÉTER : pourcentage]. Non couverts : `training.py`, `tracking.py`, `mlflow_inference.py`
(entraînement complet et MLflow volontairement hors des tests rapides).
Test proposé : `split_data` sur un petit DataFrame synthétique → vérifier 60/20/20, la
stratification et l'absence de customerID communs. Une ligne exécutée n'est pas une ligne
vérifiée : seules les assertions vérifient un comportement.

## pre-commit
`.pre-commit-config.yaml` : ruff-check (--fix) puis ruff-format, épinglés `v0.17.6` (même version
que `uv.lock`), limités à `telco_churn/`, `scripts/`, `tests/`.
Démonstration : [À COMPLÉTER — commit bloqué/modifié par le hook, puis `git diff`, re-stage,
commit réussi]. Les hooks sont locaux et contournables : la CI (TP05) refait les checks.

## Quality Gate (réflexion)
Tests = comportement ; Ruff = style et erreurs statiques ; coverage = lignes exécutées ;
Quality Gate = politique sur ces résultats. Tout peut être vert alors que le modèle est inutile,
injuste ou peu sûr : ces contrôles ne mesurent ni la valeur business ni l'équité.

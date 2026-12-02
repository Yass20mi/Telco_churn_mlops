# TP05 — GitHub Actions et DevSecOps

## CI reproductible
- Workflow : `.github/workflows/ci.yml` — déclencheurs `pull_request` et `push` sur `main`.
- Runner `ubuntu-latest`, Python 3.11 via `astral-sh/setup-uv`, `uv sync --locked`.
- Actions épinglées par SHA complet (checkout v7.0.1, setup-uv v10.4.1), permissions
  `contents: read`, aucun secret.
- Job `quality` : Ruff lint, Ruff format `--check`, pytest.
  `ruff format --check` signale les différences sans réécrire : la CI vérifie, elle ne corrige pas.
- Lien du run réussi : [À COMPLÉTER]

## Régression
Branche dédiée : `handle_unknown="error"` dans `telco_churn/pipeline.py`.
Run en échec : [LIEN] — test `test_missing_numeric_and_unknown_category_follow_policy`,
`ValueError` sur la catégorie inconnue. Réparation (`"ignore"`) : [LIEN du run vert].

## Audit des dépendances (pip-audit)
Job `dependency-audit` : `uv run --locked pip-audit` sur l'environnement installé (dépendances
dev comprises ; pas les paquets système ni toutes les plateformes du lock).
Résultat : [À COMPLÉTER — aucune vulnérabilité connue / paquet, version, advisory, version
corrigée et action proposée].

## Scan de secrets (Gitleaks)
Job `secret-scan` : Gitleaks 8.30.1, binaire officiel vérifié par checksum, sur un checkout
propre, `gitleaks dir --redact --exit-code 1 .`. Résultat : [À COMPLÉTER].
Portée : instantané des fichiers, pas l'historique Git.
Démonstration locale : règle `tp05-demo-marker` dans un fichier hors projet, marqueur
`TP05_DEMO_` + 12 caractères dans un dossier temporaire → détecté ; fichier supprimé → propre.
Un vrai secret exposé doit être révoqué/renouvelé : le supprimer du snapshot ne suffit pas,
il reste dans les anciens commits.

## Dependabot
`.github/dependabot.yml` : écosystèmes `uv` et `github-actions`, hebdomadaire.
Revue d'une PR Dependabot : lire les release notes, vérifier le saut de version (majeure ?),
lire le diff de `uv.lock`, attendre CI + pip-audit + Gitleaks verts, puis merger manuellement
(pas d'auto-merge).

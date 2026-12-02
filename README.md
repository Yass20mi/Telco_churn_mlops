# Telco Churn — projet MLOps (ESILV)

## Question business
Un opérateur télécom veut identifier les clients susceptibles de résilier (**churn**).
Le TP01 prépare un projet **reproductible** : un autre ingénieur doit pouvoir l'installer,
identifier les données et lancer l'inspection sans aide. Aucun modèle n'est entraîné ici (TP02).

## Prérequis
- Python **3.11** (testé avec 3.11.2)
- [uv](https://docs.astral.sh/uv/) pour l'environnement et les dépendances
- Git

## Installation
```bash
git clone https://github.com/Yass20mi/Telco_churn_mlops.git
cd Telco_churn_mlops
uv sync --locked
```
`uv sync --locked` installe exactement les versions enregistrées dans `uv.lock`.
Le dossier `.venv/` est créé localement et n'est pas versionné.

## Données
Le CSV n'est **pas** dans Git. Voir `references/data_source.md`.
1. Récupérer `telco.csv` (IBM Telco Customer Churn, copie fournie par l'enseignant).
2. Le placer, **sans le modifier**, dans `data/raw/telco.csv`.
3. Vérifier son empreinte : SHA-256 attendu
   `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

⚠️ Ne pas ouvrir/enregistrer le CSV avec Excel : cela modifie le fichier et son hash.

## Lancer l'inspection
```bash
uv run python -m telco_churn.dataset
```
Génère `reports/data_overview.json` : dimensions, types, cible (`Churn`), doublons de
`customerID`, valeurs manquantes et cases vides/espaces, hash de la source, versions.

## Résultats principaux
- 7 043 clients, 21 colonnes ; 0 doublon de `customerID`
- `Churn` : No 73,5 % / Yes 26,5 % (classes déséquilibrées)
- `isna()` ne détecte aucune valeur manquante, mais **`TotalCharges` contient 11 valeurs
  remplies d'un espace**, ce qui la fait lire comme du texte. Elles seront traitées au TP02.

## Reproductibilité de l'environnement
Après suppression du `.venv` et `uv sync --locked`, le rapport est identique, à l'exception de
`generated_at_utc` (voir `reports/data_overview_before.json`). Le lock fige les versions des
paquets, pas le système d'exploitation ni le matériel.

## Organisation du projet
| Emplacement | Contenu |
|---|---|
| `data/raw/` | CSV original, immuable (hors Git) |
| `telco_churn/` | Code réutilisable (package importable) |
| `references/` | Source des données, hash, rôles des colonnes |
| `reports/` | Rapports générés (inspection) |
| `notebooks/` | Exploration uniquement |
| `models/` | Modèles entraînés (TP02) |
| `tests/` | Tests (TP04) |

Projet généré avec **Cookiecutter Data Science v2** (`ccds`) : environnement **uv**,
`pyproject.toml`, pas de dataset storage, pas de code scaffold, pas de docs, **pytest**, **ruff**.
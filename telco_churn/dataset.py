"""Inspection du dataset Telco (TP01) : on regarde, on ne modifie rien."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import pandas as pd

RAW_DATA = Path("data/raw/telco.csv")
REPORT_PATH = Path("reports/data_overview.json")
TARGET = "Churn"
ID_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"  # Churn = Yes -> classe 1
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SEED = 42


def compute_sha256(path: Path) -> str:
    """Retourne l'empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_DATA) -> pd.DataFrame:
    """Lit le CSV original, sans le modifier."""
    return pd.read_csv(path)


def parse_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Conversion explicite des colonnes numériques (sans état, documentée).

    - Une case vide ou remplie d'espaces devient une valeur manquante (NaN).
    - Un texte non vide et non numérique (ex. "abc") lève une erreur : on ne le
      transforme PAS silencieusement en valeur manquante.
    Ne modifie pas le DataFrame reçu (on travaille sur une copie).
    """
    out = df.copy()
    for col in NUMERIC_FEATURES:
        text = out[col].astype("string").str.strip()
        text = text.mask(text == "")
        out[col] = pd.to_numeric(text, errors="raise").astype("float64")
    return out


def encode_target(target: pd.Series) -> pd.Series:
    """Yes -> 1, No -> 0. Toute autre valeur est une erreur."""
    unknown = set(target.dropna().unique()) - {"Yes", "No"}
    if unknown:
        raise ValueError(f"Valeurs de cible inattendues : {unknown}")
    return (target == POSITIVE_LABEL).astype(int)


def split_data(df: pd.DataFrame, seed: int = SEED):
    """Split stratifié 60/20/20 avec une seule seed (train, valid, test)."""
    from sklearn.model_selection import train_test_split

    train_df, remaining_df = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    valid_df, test_df = train_test_split(
        remaining_df, test_size=0.5, stratify=remaining_df[TARGET], random_state=seed
    )
    return train_df, valid_df, test_df


def inspect_data(df: pd.DataFrame, source: Path) -> dict:
    """Calcule les checks demandés et retourne un rapport (dictionnaire)."""
    # Cases vides ou remplies d'espaces (ex. " ") : isna() ne les voit pas.
    as_text = df.astype("string")
    blank = as_text.apply(lambda col: col.str.strip().eq("")).fillna(False)

    target_counts = df[TARGET].value_counts(dropna=False)
    return {
        "source": {
            "path": source.as_posix(),
            "sha256": compute_sha256(source),
        },
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target": {
            "column": TARGET,
            "counts": {str(k): int(v) for k, v in target_counts.items()},
            "proportions": {
                str(k): round(float(v) / len(df), 4) for k, v in target_counts.items()
            },
        },
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "missing_values_isna": {c: int(v) for c, v in df.isna().sum().items() if v > 0},
        "blank_or_whitespace_values": {c: int(v) for c, v in blank.sum().items() if v > 0},
        "environment": {
            "python": sys.version.split()[0],
            "pandas": version("pandas"),
            "platform": platform.platform(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def save_report(report: dict, path: Path = REPORT_PATH) -> None:
    """Sauvegarde le rapport en JSON (lisible par une machine)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    data = load_raw()
    report = inspect_data(data, RAW_DATA)
    save_report(report)
    print(json.dumps(report, indent=2))
    print(f"\nRapport enregistré dans {REPORT_PATH}")

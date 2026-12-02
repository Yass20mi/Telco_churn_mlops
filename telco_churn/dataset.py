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


def compute_sha256(path: Path) -> str:
    """Retourne l'empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_DATA) -> pd.DataFrame:
    """Lit le CSV original, sans le modifier."""
    return pd.read_csv(path)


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
        "blank_or_whitespace_values": {
            c: int(v) for c, v in blank.sum().items() if v > 0
        },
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
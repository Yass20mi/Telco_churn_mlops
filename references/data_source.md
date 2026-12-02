from pathlib import Path
import hashlib

import pandas as pd                                  # 🆕 1

RAW_DATA = Path("data/raw/telco.csv")


def compute_sha256(path: Path) -> str:
    """Retourne l'empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_DATA) -> pd.DataFrame:  # 🆕 2
    """Lit le CSV original, sans le modifier."""
    return pd.read_csv(path)


if __name__ == "__main__":
    print("Fichier :", RAW_DATA)
    print("SHA-256 :", compute_sha256(RAW_DATA))

    df = load_raw()                                  # 🆕 3
    print("\nDimensions :", df.shape)
    print("\nTypes des colonnes :")
    print(df.dtypes)
    print("\nCible Churn :")
    print(df["Churn"].value_counts(dropna=False))
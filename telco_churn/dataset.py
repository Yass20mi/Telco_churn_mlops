from pathlib import Path
import hashlib

RAW_DATA = Path("data/raw/telco.csv")


def compute_sha256(path: Path) -> str:
    """Retourne l'empreinte SHA-256 d'un fichier."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    print("Fichier :", RAW_DATA)
    print("SHA-256 :", compute_sha256(RAW_DATA))
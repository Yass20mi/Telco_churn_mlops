"""TP02 : charger le pipeline sauvegardé et prédire, SANS aucun fit.

Lancer dans un NOUVEAU processus :  uv run python -m telco_churn.prediction
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from telco_churn.dataset import FEATURES, ID_COLUMN, load_raw, parse_numeric

MODEL_PATH = Path("models/pipeline.joblib")
REFERENCE_PATH = Path("models/reference_predictions.csv")
TOLERANCE = 1e-9


def load_pipeline(path: Path = MODEL_PATH):
    """Charge un artifact de CONFIANCE uniquement (joblib peut exécuter du code)."""
    return joblib.load(path)


def validate_input(X: pd.DataFrame) -> pd.DataFrame:
    """Échec visible si une feature obligatoire manque (pas de prédiction silencieuse)."""
    missing = [col for col in FEATURES if col not in X.columns]
    if missing:
        raise ValueError(f"Features obligatoires manquantes : {missing}")
    return X[FEATURES]


def predict_proba_churn(pipeline, X: pd.DataFrame) -> np.ndarray:
    X = validate_input(X)
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(X)[:, classes.index(1)]


def main() -> None:
    pipeline = load_pipeline()
    reference = pd.read_csv(REFERENCE_PATH)

    # Nouveaux clients : les 6 features d'origine, sans Churn (parsing documenté)
    raw = parse_numeric(load_raw())
    new_customers = raw.set_index(ID_COLUMN).loc[reference[ID_COLUMN], FEATURES]

    proba = predict_proba_churn(pipeline, new_customers)
    pred = pipeline.predict(validate_input(new_customers))

    max_diff = float(np.abs(proba - reference["proba_churn"].to_numpy()).max())
    same_classes = bool((pred == reference["prediction"].to_numpy()).all())
    print(
        pd.DataFrame({ID_COLUMN: reference[ID_COLUMN], "proba_churn": proba, "prediction": pred})
    )
    print(
        f"\nÉcart max des probabilités vs avant sauvegarde : {max_diff:.2e} "
        f"(tolérance {TOLERANCE})"
    )
    print("Classes identiques :", same_classes)
    print("Accord :", "OK" if same_classes and max_diff <= TOLERANCE else "ÉCHEC")


if __name__ == "__main__":
    main()

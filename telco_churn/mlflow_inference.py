"""TP03 : charger le modèle via l'alias du registry, dans un NOUVEAU processus, sans fit.

Le serveur MLflow doit tourner. Lancer :  uv run python -m telco_churn.mlflow_inference
"""

import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from telco_churn.dataset import FEATURES, ID_COLUMN, load_raw, parse_numeric
from telco_churn.prediction import predict_proba_churn

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_URI = "models:/telco-churn@candidate"
TOLERANCE = 1e-9


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    loaded_pipeline = mlflow.sklearn.load_model(MODEL_URI)

    reference = pd.read_csv("reports/tp03_reference_predictions.csv")
    raw = parse_numeric(load_raw())  # même parsing documenté que TP02
    new_customers = raw.set_index(ID_COLUMN).loc[reference[ID_COLUMN], FEATURES]

    proba = predict_proba_churn(loaded_pipeline, new_customers)
    pred = loaded_pipeline.predict(new_customers)
    max_diff = float(np.abs(proba - reference["proba_churn"].to_numpy()).max())
    same = bool((pred == reference["prediction"].to_numpy()).all())

    print(f"Modèle chargé : {MODEL_URI}")
    print(pd.DataFrame({ID_COLUMN: reference[ID_COLUMN], "proba_churn": proba, "pred": pred}))
    print(f"Écart max des probabilités : {max_diff:.2e} (tolérance {TOLERANCE})")
    print("Accord :", "OK" if same and max_diff <= TOLERANCE else "ÉCHEC")


if __name__ == "__main__":
    main()

"""TP03 : suivi MLflow des candidats, enregistrement et alias du modèle choisi.

1) Terminal 1 (laisser tourner) :
   uv run mlflow server --host 127.0.0.1 --port 5000 \
       --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
2) Terminal 2 :  uv run python -m telco_churn.tracking
"""

import json
import os
from pathlib import Path
import tempfile

import mlflow
from mlflow import MlflowClient
import mlflow.data
import mlflow.sklearn
import pandas as pd

from telco_churn.dataset import (
    CATEGORICAL_FEATURES,
    FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    RAW_DATA,
    TARGET,
    compute_sha256,
    encode_target,
    load_raw,
    parse_numeric,
    split_data,
)
from telco_churn.pipeline import build_pipeline
from telco_churn.training import evaluate, git_commit, load_config, make_classifiers

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "telco-churn-tp03"
REGISTERED_NAME = "telco-churn"
ALIAS = "candidate"
REPORTS_DIR = Path("reports")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    config = load_config()
    threshold = config["threshold"]
    df = parse_numeric(load_raw())
    train_df, valid_df, _ = split_data(df, seed=config["seed"])  # même allocation que TP02
    X_train, y_train = train_df[FEATURES], encode_target(train_df[TARGET])
    X_valid, y_valid = valid_df[FEATURES], encode_target(valid_df[TARGET])

    # Descriptions des datasets (la cible est décrite, mais n'est PAS une feature)
    train_dataset = mlflow.data.from_pandas(
        train_df[[ID_COLUMN, *FEATURES, TARGET]], name="telco_train", targets=TARGET
    )
    valid_dataset = mlflow.data.from_pandas(
        valid_df[[ID_COLUMN, *FEATURES, TARGET]], name="telco_validation", targets=TARGET
    )

    tags = {"git_commit": git_commit(), "data_sha256": compute_sha256(RAW_DATA)}
    provenance = {
        "data_path": RAW_DATA.as_posix(),
        "data_sha256": tags["data_sha256"],
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "excluded": [ID_COLUMN, TARGET],
        "class_mapping": {"Yes": 1, "No": 0},
        "split": {**config["split"], "seed": config["seed"]},
        "allocation_reference": "reports/split_allocation.csv (TP02)",
        "evaluation": {
            "dataset": "validation",
            "primary_metric": "average_precision (scores continus classe 1)",
            "threshold_metrics": f"precision/recall/F1 au seuil {threshold}",
            "confusion_matrix_order": "labels=[0, 1] ; lignes = vrai, colonnes = prédit",
        },
        "test_set": "réservé",
    }

    results = []
    for name, classifier in make_classifiers(config).items():
        with mlflow.start_run(run_name=name) as run:
            hyper = {k: v for k, v in config["models"][name].items()}
            mlflow.log_params(
                {
                    "model_type": type(classifier).__name__,
                    "random_state": config["seed"],
                    "threshold": threshold,
                    **hyper,
                }
            )
            mlflow.set_tags(tags)
            mlflow.log_input(train_dataset, context="training")
            mlflow.log_input(valid_dataset, context="validation")

            pipe = build_pipeline(classifier)
            pipe.fit(X_train, y_train)
            m = evaluate(pipe, X_valid, y_valid, threshold)
            mlflow.log_metrics(
                {
                    "val_average_precision": m["average_precision"],
                    "val_precision": m["precision"],
                    "val_recall": m["recall"],
                    "val_f1": m["f1"],
                    "val_accuracy": m["accuracy"],
                }
            )
            cm = pd.DataFrame(
                [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                index=["true_0", "true_1"],
                columns=["pred_0", "pred_1"],
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "validation_confusion_matrix.csv"
                cm.to_csv(path)
                mlflow.log_artifact(str(path))
            mlflow.log_dict(provenance, "provenance.json")

            model_info = mlflow.sklearn.log_model(
                sk_model=pipe,
                name="churn_pipeline",
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )
            results.append(
                {
                    "run_id": run.info.run_id,
                    "candidate": name,
                    "model_uri": model_info.model_uri,
                    "val_average_precision": m["average_precision"],
                    "val_recall": m["recall"],
                    "val_f1": m["f1"],
                    "_pipe": pipe,
                }
            )
            print(f"{name:20s} run_id={run.info.run_id}  AP={m['average_precision']}")

    best = max(results, key=lambda r: r["val_average_precision"])
    version = mlflow.register_model(best["model_uri"], REGISTERED_NAME)
    MlflowClient().set_registered_model_alias(REGISTERED_NAME, ALIAS, version.version)

    REPORTS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "_pipe"} for r in results])
    table["decision"] = [
        "sélectionné" if r is best else "non retenu (AP plus faible)" for r in results
    ]
    table.to_csv(REPORTS_DIR / "tp03_runs.csv", index=False)

    # Prédictions de référence du modèle choisi (pour vérifier le rechargement)
    sample = valid_df.head(5)
    pipe = best["_pipe"]
    pd.DataFrame(
        {
            ID_COLUMN: sample[ID_COLUMN],
            "proba_churn": pipe.predict_proba(sample[FEATURES])[:, list(pipe.classes_).index(1)],
            "prediction": pipe.predict(sample[FEATURES]),
        }
    ).to_csv(REPORTS_DIR / "tp03_reference_predictions.csv", index=False)

    handover = {
        "selected_candidate": best["candidate"],
        "source_run_id": best["run_id"],
        "logged_model_uri": best["model_uri"],
        "registered_model": REGISTERED_NAME,
        "registered_version": version.version,
        "alias": ALIAS,
        "git_commit": tags["git_commit"],
        "data_sha256": tags["data_sha256"],
        "selection_rule": "max val_average_precision (fixée avant comparaison)",
    }
    (REPORTS_DIR / "tp03_handover.json").write_text(
        json.dumps(handover, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + json.dumps(handover, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

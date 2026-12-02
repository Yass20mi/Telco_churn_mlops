"""TP02 : entraînement, comparaison équitable, sauvegarde du pipeline choisi.

Lancer depuis la racine du projet :  uv run python -m telco_churn.training
"""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.tree import DecisionTreeClassifier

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

CONFIG_PATH = Path("configs/train.json")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_classifiers(config: dict) -> dict:
    """Trois classifieurs appris, configurés depuis le fichier de config."""
    seed = config["seed"]
    params = config["models"]
    return {
        "logistic_regression": LogisticRegression(**params["logistic_regression"]),
        "decision_tree": DecisionTreeClassifier(**params["decision_tree"], random_state=seed),
        "random_forest": RandomForestClassifier(**params["random_forest"], random_state=seed),
    }


def positive_scores(model, X: pd.DataFrame):
    """Probabilité de la classe 1 (Churn=Yes), colonne trouvée via classes_."""
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]


def evaluate(model, X: pd.DataFrame, y: pd.Series, threshold: float) -> dict:
    """AP sur scores continus ; precision/recall/F1/accuracy au seuil fixe."""
    scores = positive_scores(model, X)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": round(float(average_precision_score(y, scores)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def git_commit() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def main() -> None:
    config = load_config()
    threshold = config["threshold"]

    df = parse_numeric(load_raw())
    train_df, valid_df, test_df = split_data(df, seed=config["seed"])
    X_train, y_train = train_df[FEATURES], encode_target(train_df[TARGET])
    X_valid, y_valid = valid_df[FEATURES], encode_target(valid_df[TARGET])

    # Allocation des clients (preuve que les 3 ensembles sont disjoints et figés)
    allocation = pd.concat(
        [
            pd.DataFrame({ID_COLUMN: train_df[ID_COLUMN], "split": "train"}),
            pd.DataFrame({ID_COLUMN: valid_df[ID_COLUMN], "split": "validation"}),
            pd.DataFrame({ID_COLUMN: test_df[ID_COLUMN], "split": "test"}),
        ]
    )
    REPORTS_DIR.mkdir(exist_ok=True)
    allocation.to_csv(REPORTS_DIR / "split_allocation.csv", index=False)

    # Baseline + 3 modèles appris : mêmes features, même split, mêmes métriques
    candidates = {"baseline_most_frequent": DummyClassifier(strategy="most_frequent")}
    candidates.update(make_classifiers(config))

    results, fitted = [], {}
    for name, classifier in candidates.items():
        pipe = build_pipeline(classifier)  # pipeline NEUF pour chaque candidat
        start = time.perf_counter()
        pipe.fit(X_train, y_train)  # fit sur le TRAIN uniquement
        fit_seconds = round(time.perf_counter() - start, 3)
        metrics = evaluate(pipe, X_valid, y_valid, threshold)  # VALIDATION uniquement
        results.append({"model": name, "fit_seconds": fit_seconds, **metrics})
        fitted[name] = pipe

    table = pd.DataFrame(results).sort_values("average_precision", ascending=False)
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

    # Règle de sélection fixée AVANT : meilleure average precision (modèles appris)
    learned = table[table["model"] != "baseline_most_frequent"]
    selected_name = learned.iloc[0]["model"]
    selected = fitted[selected_name]
    print(f"\nModèle choisi (max {config['primary_metric']} en validation) : {selected_name}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(selected, MODELS_DIR / "pipeline.joblib")

    # Prédictions de référence pour vérifier le rechargement (5 clients de validation)
    sample = valid_df.head(5)
    pd.DataFrame(
        {
            ID_COLUMN: sample[ID_COLUMN],
            "proba_churn": positive_scores(selected, sample[FEATURES]),
            "prediction": selected.predict(sample[FEATURES]),
        }
    ).to_csv(MODELS_DIR / "reference_predictions.csv", index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": selected_name,
        "model_params": selected.named_steps["classifier"].get_params(),
        "source": {"path": RAW_DATA.as_posix(), "sha256": compute_sha256(RAW_DATA)},
        "split": {
            **config["split"],
            "seed": config["seed"],
            "allocation_file": "reports/split_allocation.csv",
            "sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        },
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "excluded_from_features": [ID_COLUMN, TARGET],
        "target": {"column": TARGET, "positive_class": "Yes", "encoding": {"Yes": 1, "No": 0}},
        "preprocessing": {
            "input_parsing": "numériques : blanc/espaces -> NaN ; texte non numérique -> erreur",
            "numeric": "SimpleImputer(median) + StandardScaler",
            "categorical": "SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown=ignore)",
        },
        "threshold": threshold,
        "primary_metric": config["primary_metric"],
        "validation_metrics": learned.iloc[0].to_dict(),
        "test_set": "réservé, non utilisé pour la sélection",
        "code": {"git_commit": git_commit()},
        "environment": {
            "python": sys.version.split()[0],
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "joblib": version("joblib"),
        },
    }
    (MODELS_DIR / "pipeline_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print("Sauvegardé : models/pipeline.joblib + models/pipeline_metadata.json")


if __name__ == "__main__":
    main()

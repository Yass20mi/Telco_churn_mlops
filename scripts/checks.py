"""TP02 étape 5 : vérifications ciblées (preuves de fiabilité)."""

import numpy as np
import pandas as pd

from telco_churn.dataset import (
    FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    load_raw,
    parse_numeric,
    split_data,
)
from telco_churn.prediction import load_pipeline, predict_proba_churn

pipe = load_pipeline()
df = parse_numeric(load_raw())
train_df, valid_df, test_df = split_data(df)


def check(label: str, ok: bool) -> None:
    print(("OK    " if ok else "ÉCHEC ") + label)


# 1. Aucun client dans deux ensembles à la fois
ids = [set(d[ID_COLUMN]) for d in (train_df, valid_df, test_df)]
check(
    "customerID disjoints entre train / validation / test",
    not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]),
)

# 2. Les médianes apprises viennent du TRAIN (pas de tout le dataset)
imputer = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
learned = imputer.statistics_.copy()
check(
    "médianes de l'imputer = médianes du train",
    np.allclose(learned, train_df[NUMERIC_FEATURES].median().to_numpy()),
)
print(
    "      train :",
    learned.tolist(),
    "| dataset complet :",
    df[NUMERIC_FEATURES].median().tolist(),
)

# 3. Une prédiction ne réentraîne rien (statistiques inchangées)
predict_proba_churn(pipe, valid_df[FEATURES])
check("predict ne modifie pas les médianes apprises", np.array_equal(learned, imputer.statistics_))

# 4. Valeur numérique manquante + catégorie inconnue -> politique documentée
odd = valid_df[FEATURES].head(2).copy()
odd.loc[odd.index[0], "TotalCharges"] = np.nan
odd.loc[odd.index[1], "PaymentMethod"] = "Crypto wallet"  # jamais vue au train
assert "Crypto wallet" not in set(train_df["PaymentMethod"])
proba = predict_proba_churn(pipe, odd)
check(
    "NaN numérique (imputé) et catégorie inconnue (ignorée) -> 2 probabilités valides",
    len(proba) == 2 and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all(),
)

# 5. Une feature obligatoire manquante -> échec visible
try:
    predict_proba_churn(pipe, valid_df[FEATURES].drop(columns=["Contract"]).head(3))
    check("feature manquante rejetée", False)
except ValueError as err:
    check(f"feature manquante rejetée ({err})", True)

# 6. Texte non numérique -> erreur (pas transformé en NaN en silence)
bad = pd.DataFrame({"tenure": ["5"], "MonthlyCharges": ["20"], "TotalCharges": ["abc"]})
try:
    parse_numeric(bad)
    check("texte non numérique rejeté", False)
except ValueError:
    check("texte non numérique rejeté par parse_numeric", True)

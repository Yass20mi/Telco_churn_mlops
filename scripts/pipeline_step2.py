"""TP02 étape 2 : un seul fit entraîne le preprocessing ET le classifieur."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from telco_churn.dataset import (
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    encode_target,
    load_raw,
    parse_numeric,
    split_data,
)
from telco_churn.pipeline import build_pipeline

df = parse_numeric(load_raw())
train_df, valid_df, test_df = split_data(df)

X_train, y_train = train_df[FEATURES], encode_target(train_df[TARGET])
X_valid, y_valid = valid_df[FEATURES], encode_target(valid_df[TARGET])

pipe = build_pipeline(LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)  # UN seul fit : imputer, scaler, encoder ET modèle, sur le train
pred = pipe.predict(X_valid)  # la validation réutilise ce qui a été appris sur le train

print("TotalCharges manquantes après parsing :", int(df["TotalCharges"].isna().sum()))
print(f"Accuracy validation = {accuracy_score(y_valid, pred):.3f}")
print("Confusion matrix (labels=[0, 1] ; lignes = vrai, colonnes = prédit)")
print(confusion_matrix(y_valid, pred, labels=[0, 1]))

imputer = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
print("\nMédianes apprises par l'imputer :", imputer.statistics_.tolist())
print("Médianes du TRAIN uniquement      :", train_df[NUMERIC_FEATURES].median().tolist())

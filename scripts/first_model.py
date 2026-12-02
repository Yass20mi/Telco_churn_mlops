"""TP02 étape 1 : premier modèle (2 features) + baseline, évalués sur la validation."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from telco_churn.dataset import load_raw

SEED = 42

df = load_raw()

# Split 60 / 20 / 20, stratifié, une seule seed
train_df, remaining_df = train_test_split(
    df, test_size=0.4, stratify=df["Churn"], random_state=SEED
)
valid_df, test_df = train_test_split(
    remaining_df, test_size=0.5, stratify=remaining_df["Churn"], random_state=SEED
)
print("Tailles train / valid / test :", len(train_df), len(valid_df), len(test_df))

first_features = ["tenure", "MonthlyCharges"]
X_train = train_df[first_features]
y_train = train_df["Churn"].map({"No": 0, "Yes": 1})
X_valid = valid_df[first_features]
y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
first_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

for name, model in [("baseline", baseline), ("logistic", first_model)]:
    pred = model.predict(X_valid)
    print(f"\n{name} — accuracy validation = {accuracy_score(y_valid, pred):.3f}")
    print("Confusion matrix (labels=[0, 1] ; lignes = vrai, colonnes = prédit)")
    print(confusion_matrix(y_valid, pred, labels=[0, 1]))

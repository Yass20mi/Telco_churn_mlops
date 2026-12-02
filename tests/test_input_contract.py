"""Contrat d'entrée : features obligatoires et variations autorisées."""

import numpy as np
import pytest

from telco_churn.prediction import predict_proba_churn


def test_missing_required_feature_is_rejected(fitted_pipeline, sample_features):
    """Défaut détecté : une colonne disparue donnerait une prédiction fausse en silence."""
    broken = sample_features.drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Contract"):
        predict_proba_churn(fitted_pipeline, broken)


def test_missing_numeric_and_unknown_category_follow_policy(fitted_pipeline, sample_features):
    """Défaut détecté : un NaN ou une catégorie jamais vue ferait planter l'inférence."""
    unknown = "Crypto wallet"
    assert unknown not in set(sample_features["PaymentMethod"])  # vraiment absente au fit

    batch = sample_features.head(3).copy()
    batch.loc[batch.index[0], "TotalCharges"] = np.nan  # imputé (médiane du train)
    batch.loc[batch.index[1], "PaymentMethod"] = unknown  # ignoré par OneHotEncoder

    proba = predict_proba_churn(fitted_pipeline, batch)
    assert proba.shape == (3,)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()

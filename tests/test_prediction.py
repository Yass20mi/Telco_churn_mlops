"""Contrat de sortie : les probabilités sont valides (pas forcément bien calibrées)."""

import numpy as np


def test_probability_contract(fitted_pipeline, sample_features):
    """Défaut détecté : mauvaise forme, valeurs hors [0, 1] ou mauvaise colonne positive."""
    probabilities = fitted_pipeline.predict_proba(sample_features)

    assert probabilities.shape == (len(sample_features), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-9)

    classes = list(fitted_pipeline.classes_)
    assert classes == [0, 1]  # ordre des colonnes documenté
    positive = probabilities[:, classes.index(1)]
    np.testing.assert_allclose(positive, 1 - probabilities[:, classes.index(0)])

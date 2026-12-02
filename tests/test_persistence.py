"""Sauvegarde/rechargement : le pipeline complet conserve ses prédictions."""

import joblib
import numpy as np


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    """Défaut détecté : sauver seulement le classifieur, ou un artifact incomplet."""
    artifact = tmp_path / "pipeline.joblib"
    before = fitted_pipeline.predict_proba(sample_features)

    joblib.dump(fitted_pipeline, artifact)
    reloaded = joblib.load(artifact)  # notre propre artifact, de confiance
    after = reloaded.predict_proba(sample_features)

    np.testing.assert_allclose(after, before, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        reloaded.predict(sample_features), fitted_pipeline.predict(sample_features)
    )

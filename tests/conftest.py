"""Fixtures partagées : petites données synthétiques (pas le vrai CSV, pas MLflow)."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.pipeline import build_pipeline


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """16 clients inventés avec les 6 features du contrat TP02."""
    return pd.DataFrame(
        {
            "tenure": [1, 2, 5, 8, 12, 15, 20, 24, 30, 36, 40, 48, 55, 60, 66, 72],
            "MonthlyCharges": [
                95.0,
                89.5,
                80.0,
                99.9,
                70.2,
                85.0,
                60.5,
                55.0,
                45.3,
                50.0,
                30.0,
                25.5,
                20.0,
                35.0,
                40.0,
                19.9,
            ],
            "TotalCharges": [
                95.0,
                179.0,
                400.0,
                799.2,
                842.4,
                1275.0,
                1210.0,
                1320.0,
                1359.0,
                1800.0,
                1200.0,
                1224.0,
                1100.0,
                2100.0,
                2640.0,
                1432.8,
            ],
            "Contract": ["Month-to-month"] * 8 + ["One year"] * 4 + ["Two year"] * 4,
            "InternetService": ["Fiber optic", "DSL", "No", "Fiber optic"] * 4,
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            * 4,
        }
    )


@pytest.fixture
def sample_target() -> pd.Series:
    """Les deux classes sont présentes (1 = churn)."""
    return pd.Series([1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0])


@pytest.fixture
def fitted_pipeline(sample_features, sample_target):
    """Le VRAI pipeline du projet, entraîné sur les données synthétiques uniquement."""
    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    return pipe.fit(sample_features, sample_target)

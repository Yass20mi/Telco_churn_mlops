"""Parsing des entrées numériques (extension TP04)."""

import pandas as pd
import pytest

from telco_churn.dataset import parse_numeric


def test_whitespace_becomes_missing_but_text_is_rejected():
    """Défaut détecté : un texte invalide transformé en NaN en silence."""
    blank = pd.DataFrame({"tenure": ["1"], "MonthlyCharges": ["20"], "TotalCharges": ["  "]})
    assert parse_numeric(blank)["TotalCharges"].isna().all()

    malformed = blank.assign(TotalCharges=["abc"])
    with pytest.raises(ValueError):
        parse_numeric(malformed)

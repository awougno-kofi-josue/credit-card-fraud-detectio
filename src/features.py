"""Leak-free feature engineering transformer for credit card fraud detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PCA_COLS = [f"V{i}" for i in range(1, 29)]
ENGINEERED_COLS = [
    "Hour_sin",
    "Hour_cos",
    "Is_Night",
    "Log_Amount",
    "Is_Zero_Amount",
    "High_Amount",
    "PCA_L2_Norm",
]
MODEL_FEATURE_COLS = PCA_COLS + ENGINEERED_COLS


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Build domain & cyclical features without train/test leakage.

    Parameters
    ----------
    high_amount_quantile : float, default=0.95
        Quantile fitted strictly on the training fold to flag high-value transactions.
    night_hours : tuple[int, int], default=(0, 6)
        Inclusive start and inclusive end hour (24h relative cycle) for night flag.
    """

    def __init__(self, high_amount_quantile: float = 0.95, night_hours: tuple[int, int] = (0, 6)):
        self.high_amount_quantile = high_amount_quantile
        self.night_hours = night_hours

    def fit(self, X: pd.DataFrame, y=None):
        df = self._as_dataframe(X)
        self.high_amount_threshold_ = float(np.quantile(df["Amount"].to_numpy(dtype=float), self.high_amount_quantile))
        self.feature_names_out_ = list(MODEL_FEATURE_COLS)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = self._as_dataframe(X)
        hour = (df["Time"].to_numpy(dtype=float) / 3600.0) % 24.0
        angle = 2.0 * np.pi * hour / 24.0
        hour_sin = np.sin(angle)
        hour_cos = np.cos(angle)
        is_night = ((hour >= self.night_hours[0]) & (hour <= self.night_hours[1])).astype(float)

        amount = np.clip(df["Amount"].to_numpy(dtype=float), a_min=0.0, a_max=None)
        log_amount = np.log1p(amount)
        is_zero = (amount == 0.0).astype(float)
        high_amount = (amount >= self.high_amount_threshold_).astype(float)

        pca_matrix = df[PCA_COLS].to_numpy(dtype=float)
        pca_norm = np.linalg.norm(pca_matrix, axis=1)

        out = np.column_stack([
            pca_matrix,
            hour_sin,
            hour_cos,
            is_night,
            log_amount,
            is_zero,
            high_amount,
            pca_norm,
        ])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_FEATURE_COLS, dtype=object)

    @staticmethod
    def _as_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("FraudFeatureEngineer expects a pandas DataFrame with Time, Amount, and V1..V28.")

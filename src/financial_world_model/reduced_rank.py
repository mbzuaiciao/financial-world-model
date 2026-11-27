"""Rank-two predictive compression using observations only, float64 NumPy.

Truncate the fitted OUTPUT matrix, not the coefficient matrix. Channel scaling
is supplied by the experiment, so no simulator constants or states enter here.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReducedRank2:
    x_mean: np.ndarray
    y_mean: np.ndarray
    encoder: np.ndarray
    decoder: np.ndarray
    embedding_scale: np.ndarray
    fitted_output_singular_values: np.ndarray
    unconstrained_train_sse: float

    @classmethod
    def fit(cls, features, targets):
        features, targets = np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)
        if (features.ndim != 2 or targets.ndim != 2 or len(features) != len(targets)
                or len(features) < 2 or min(features.shape[1], targets.shape[1]) < 2):
            raise ValueError("Expected aligned matrices with at least two rows/features/targets")
        x_mean, y_mean = features.mean(axis=0), targets.mean(axis=0)
        x, y = features - x_mean, targets - y_mean
        coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
        fitted = x @ coefficients
        _, singular_values, vt = np.linalg.svd(fitted, full_matrices=False)
        v2 = vt[:2].T.copy()
        for k in range(2):
            if v2[np.argmax(np.abs(v2[:, k])), k] < 0:
                v2[:, k] *= -1
        encoder = coefficients @ v2
        sd = (x @ encoder).std(axis=0, ddof=0)
        return cls(x_mean, y_mean, encoder, v2.T, np.where(sd == 0, 1., sd),
                   singular_values, float(np.sum((y - fitted)**2)))

    def raw_encode(self, features):
        return (np.asarray(features, dtype=np.float64) - self.x_mean) @ self.encoder

    def encode(self, features):
        """Train-SD rescaling only; it preserves the affine readout feature space."""
        return self.raw_encode(features) / self.embedding_scale

    def predict_target(self, features):
        """Direct standardized target prediction, distinct from forecast readouts."""
        return self.y_mean + self.raw_encode(features) @ self.decoder

    def objective(self, features, targets):
        residual = np.asarray(targets, dtype=np.float64) - self.predict_target(features)
        sse = float(np.sum(residual**2))
        return {"sum_squared_residuals": sse, "mean_squared_residual_per_coordinate": sse / residual.size,
                "frobenius_residual_norm": float(np.sqrt(sse)), "rows": len(residual),
                "standardized_target_coordinates": residual.shape[1]}

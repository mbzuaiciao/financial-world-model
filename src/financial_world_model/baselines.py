"""EXP-001 observation-only forecasts and known-parameter causal filtering.

No hidden labels, fitting of simulator parameters, or smoothing in this module.
The generic affine fit is also used separately by supervised evaluation probes.
"""

from dataclasses import dataclass

import numpy as np

from financial_world_model.simulator import A, C, H, Q, R


HORIZONS = (1, 4, 12)
ORIGINS = np.arange(3, 88)


def causal_windows(observations):
    """(N,100,3) -> (N,85,4,3), oldest to newest, ending at t=3..87."""
    observations = np.asarray(observations, dtype=np.float64)
    if observations.ndim != 3 or observations.shape[1:] != (100, 3):
        raise ValueError("Expected observations shaped (N,100,3)")
    return np.stack([observations[:, t - 3:t + 1] for t in ORIGINS], axis=1)


@dataclass(frozen=True)
class AffineOLS:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, features):
        features = np.asarray(features, dtype=np.float64)
        standardized = (features - self.mean) / self.scale
        return standardized @ self.coefficients[:-1] + self.coefficients[-1]


def fit_affine_ols(features, targets):
    """Fit once on training rows; zero-SD features use scale 1, no target scaling."""
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if features.ndim != 2 or targets.ndim != 2 or len(features) != len(targets):
        raise ValueError("Expected aligned 2D feature and multi-output target arrays")
    mean, scale = features.mean(axis=0), features.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    design = np.column_stack(((features - mean) / scale, np.ones(len(features))))
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
    return AffineOLS(mean, scale, coefficients)


def fit_linear_forecasters(observations):
    """Observation-only fitting: no hidden-state argument or access to histories."""
    features = causal_windows(observations).reshape(-1, 12)
    return {h: fit_affine_ols(features, observations[:, ORIGINS + h].reshape(-1, 3))
            for h in HORIZONS}


def kalman_predict(mean, covariance, transition, process_covariance):
    predicted = transition @ covariance @ transition.T + process_covariance
    return mean @ transition.T, (predicted + predicted.T) / 2


def kalman_update(mean, covariance, observation, measurement, noise_covariance, intercept):
    """Gaussian conditioning using a solve and the Joseph covariance expression.

    Means/observations may be batched; covariance is shared for identical timing.
    """
    innovation = observation - intercept - mean @ measurement.T
    innovation_covariance = measurement @ covariance @ measurement.T + noise_covariance
    gain = np.linalg.solve(innovation_covariance, measurement @ covariance).T
    posterior_mean = mean + innovation @ gain.T
    residual_map = np.eye(covariance.shape[0]) - gain @ measurement
    posterior_covariance = (residual_map @ covariance @ residual_map.T
                            + gain @ noise_covariance @ gain.T)
    return posterior_mean, (posterior_covariance + posterior_covariance.T) / 2


def kalman_filter(windows):
    """Filter each four-observation window independently, resetting N(0,I).

    Input (...,4,3); returns mean (...,2) at the last observed week and the
    shared (2,2) posterior covariance. Update the first observation BEFORE any
    prediction. No data before the window, after it, or hidden states are read.
    """
    windows = np.asarray(windows, dtype=np.float64)
    if windows.shape[-2:] != (4, 3):
        raise ValueError("Expected four observations with three channels")
    mean, covariance = np.zeros(windows.shape[:-2] + (2,)), np.eye(2)
    for step in range(4):
        if step:
            mean, covariance = kalman_predict(mean, covariance, A, Q)
        mean, covariance = kalman_update(mean, covariance, windows[..., step, :], H, R, C)
    return mean, covariance


def kalman_forecast(filtered_mean, horizon):
    """Future observation mean only; no future observations or measurement update."""
    return C + filtered_mean @ (H @ np.linalg.matrix_power(A, horizon)).T


def predict_forecasters(observations, linear_models):
    """Return three forecast families and filtered states from observations only."""
    windows = causal_windows(observations)
    filtered_mean, covariance = kalman_filter(windows)
    predictions = {
        "persistence": {h: windows[:, :, -1].copy() for h in HORIZONS},
        "linear_ols": {h: linear_models[h].predict(windows.reshape(*windows.shape[:2], 12))
                       for h in HORIZONS},
        "kalman_known": {h: kalman_forecast(filtered_mean, h) for h in HORIZONS},
    }
    return predictions, filtered_mean, covariance

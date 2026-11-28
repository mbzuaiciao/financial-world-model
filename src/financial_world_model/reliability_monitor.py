"""EXP-012's two fixed causal scores and descriptive reliability arithmetic."""
from dataclasses import dataclass

import numpy as np

from .baselines import ORIGINS
from .sample_efficiency import require_finite_arrays

MONITORED_ORIGINS = np.arange(15, 88)
PERCENTILES = (50, 75, 90, 95)
SCORE_NAMES = ('prediction_residual', 'marginal_observation')


def one_step_residuals(observations, model, origins=ORIGINS):
    """Native y_(k+1) minus predictive readout from observations ending at k."""
    z = model.encoder.encode(observations, origins)
    prediction = model.dynamics.forecast(z, 1)
    residuals = observations[:, np.asarray(origins)+1]-prediction
    require_finite_arrays(residuals)
    return residuals


def positive_definite(matrix):
    require_finite_arrays(matrix)
    if matrix.shape != (3, 3) or not np.array_equal(matrix, matrix.T):
        raise ValueError('Expected symmetric native three-channel matrix')
    np.linalg.cholesky(matrix)  # No flooring, projection, pseudoinverse or fallback.
    if np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError('Non-positive-definite fitted matrix')


@dataclass(frozen=True)
class ResidualMonitor:
    M: np.ndarray
    observation_mean: np.ndarray
    D: np.ndarray

    @classmethod
    def fit(cls, observations, model):
        """Training A only: uncentered residual moment and centered observation law."""
        residuals = one_step_residuals(observations, model).reshape(-1, 3)
        M = residuals.T @ residuals/len(residuals)
        y = observations.reshape(-1, 3)
        mean = y.mean(axis=0)
        centered = y-mean
        D = centered.T @ centered/len(y)
        positive_definite(M)
        positive_definite(D)
        require_finite_arrays(mean)
        for array in (M, mean, D):
            array.setflags(write=False)
        return cls(M, mean, D), {'residual_rows': len(residuals), 'observation_rows': len(y),
            'residual_mean_native_channels': residuals.mean(axis=0).tolist(),
            'residual_second_moment_eigenvalues': np.linalg.eigvalsh(M).tolist(),
            'observation_covariance_eigenvalues': np.linalg.eigvalsh(D).tolist(),
            'M_condition_number': float(np.linalg.cond(M)), 'D_condition_number': float(np.linalg.cond(D))}

    def scores(self, observations, model):
        # k=3..86: resolved observations y4..87. No y88 or later enters scores.
        residuals = one_step_residuals(observations, model, np.arange(3, 87))
        centered = observations[:, 4:88]-self.observation_mean
        scores = {}
        for name, rows, matrix in ((SCORE_NAMES[0], residuals, self.M),
                                   (SCORE_NAMES[1], centered, self.D)):
            flat = rows.reshape(-1, 3)
            energy = np.sum(flat*np.linalg.solve(matrix, flat.T).T, axis=1).reshape(rows.shape[:2])
            scores[name] = np.stack([energy[:, i:i+12].mean(axis=1) for i in range(73)], axis=1)
        require_finite_arrays(*scores.values())
        return scores


def calibrate(scores):
    """Only A137; 95 is the sole alert threshold, others describe risk-coverage."""
    return {name: {str(p): float(np.quantile(values, p/100, method='linear')) for p in PERCENTILES}
            for name, values in scores.items()}


def score_summary(score, threshold):
    require_finite_arrays(score)
    flags = score > threshold
    return {'histories': score.shape[0], 'origins_per_history': score.shape[1], 'count': score.size,
            'minimum': float(score.min()), 'maximum': float(score.max()), 'mean': float(score.mean()),
            'population_sd': float(score.std()),
            'percentiles': {str(p): float(np.quantile(score, p/100, method='linear')) for p in PERCENTILES},
            'alert_threshold': threshold, 'alert_count': int(flags.sum()), 'alert_fraction': float(flags.mean()),
            'per_history_alert_counts': flags.sum(axis=1).tolist()}


def average_ranks(values):
    """One-based average ranks, exact ties; no scipy dependency."""
    values = np.asarray(values, dtype=float).ravel()
    require_finite_arrays(values)
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0)+1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values))
    ranks[order] = np.repeat((starts+ends+1)/2, ends-starts)
    return ranks


def auroc(shifted, reference):
    """P(score_shift > score_A) + .5 P(tie), via Mann-Whitney ranks."""
    shifted, reference = np.asarray(shifted).ravel(), np.asarray(reference).ravel()
    if not len(shifted) or not len(reference):
        return None
    ranks = average_ranks(np.r_[shifted, reference])
    n, m = len(shifted), len(reference)
    return float((ranks[:n].sum()-n*(n+1)/2)/(n*m))


def spearman(score, absolute_error):
    a, b = average_ranks(score), average_ranks(absolute_error)
    if a.shape != b.shape:
        raise ValueError('Matched score/error origins required')
    a, b = a-a.mean(), b-b.mean()
    denominator = np.sqrt((a @ a)*(b @ b))
    return float(a @ b/denominator) if denominator else None


def error_group(conditional, realized, mask):
    require_finite_arrays(conditional, realized)
    count = int(mask.sum())
    result = {'available': bool(count), 'count': count, 'retained_fraction': count/mask.size}
    if not count:
        return {**result, 'reason': 'empty group; no replacement'}
    c, y = conditional[mask], realized[mask]
    return {**result, 'conditional_rmse_bp': float(np.sqrt(np.mean(c*c))),
            'conditional_signed_bias_bp': float(c.mean()), 'realized_rmse_bp': float(np.sqrt(np.mean(y*y)))}


def reliability_report(score, thresholds, conditional, realized):
    flags = score > thresholds['95']
    all_origins = np.ones(score.shape, dtype=bool)
    groups = {name: error_group(conditional, realized, mask) for name, mask in
              (('all', all_origins), ('alerted', flags), ('unalerted', ~flags))}
    curves = {}
    for p in (*PERCENTILES, 100):
        mask = score <= thresholds[str(p)] if p != 100 else all_origins
        group = error_group(conditional, realized, mask)
        group['calibration_score_threshold'] = thresholds[str(p)] if p != 100 else None
        group['conditional_rmse_ratio_to_all'] = (group['conditional_rmse_bp']/groups['all']['conditional_rmse_bp']
            if group['available'] and groups['all']['conditional_rmse_bp'] > 0 else None)
        curves[str(p)] = group
    return {'h12_groups': groups, 'risk_coverage': curves,
            'spearman_score_vs_absolute_h12_conditional_error': spearman(score, np.abs(conditional))}


def detection_gate(fractions):
    if len(fractions) != 3 or any(v is None or not np.isfinite(v) or not 0 <= v <= 1 for v in fractions):
        return {'available': False, 'passed': False, 'reason': 'three finite world fractions required'}
    checks = {'A_false_alert_at_most_0_10': fractions[0] <= .10,
              'B_alert_at_least_0_50': fractions[1] >= .50, 'C_alert_at_least_0_50': fractions[2] >= .50}
    return {'available': True, 'passed': bool(all(checks.values())),
            'criteria': {k: bool(v) for k, v in checks.items()}, 'fractions_A_B_C': list(fractions)}


def independent_alert_bootstrap(c_flags, a_flags):
    """Independent C then A history draws, not paired across unrelated worlds."""
    c, a = np.asarray(c_flags), np.asarray(a_flags)
    if c.shape != (75, 73) or a.shape != (75, 73) or c.dtype != bool or a.dtype != bool:
        raise ValueError('Expected two Boolean 75 histories x 73 origins arrays')
    c, a = c.mean(axis=1), a.mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(141))
    ci = rng.integers(0, 75, (2000, 75))
    ai = rng.integers(0, 75, (2000, 75))
    values = c[ci].mean(axis=1)-a[ai].mean(axis=1)
    interval = np.quantile(values, [.025, .975], method='linear')
    return {'available': True, 'C_minus_A_alert_fraction': float(c.mean()-a.mean()),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 141, 'draws': 2000, 'histories_per_world': 75, 'origins_retained': 73,
            'resampling': 'independent whole histories within C and A; C index matrix drawn first then A',
            'quantile_method': 'linear', 'uncertainty': 'test-history variation conditional on fixed fitted model/calibration/worlds; excludes calibration and parameter uncertainty'}

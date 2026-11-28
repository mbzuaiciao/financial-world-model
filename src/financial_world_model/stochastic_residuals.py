"""EXP-007 fixed recursive means with analytic, jointly correlated residual noise."""
from dataclasses import dataclass

import numpy as np

from .baselines import ORIGINS
from .state_space import NORMAL_90

VARIANCE_FLOOR = 1e-6  # bp^2 (or bp-weeks squared for the scalar path sum)


def finite(*arrays):
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite stochastic residual calculation; no replacement')


def covariance_info(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    finite(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Square covariance required')
    values = np.linalg.eigvalsh((matrix+matrix.T)/2)
    # Accept only floating-point PSD roundoff; do not clip or change eigenvalues.
    tolerance = 100*np.finfo(np.float64).eps*len(matrix)*max(1., float(np.max(abs(values))))
    if not np.allclose(matrix, matrix.T, rtol=0, atol=tolerance) or values.min() < -tolerance:
        raise ValueError('Invalid covariance; no projection/shrinkage/refit')
    return {'eigenvalues': values.tolist(), 'rank': int(np.linalg.matrix_rank(matrix)),
            'psd_roundoff_tolerance': tolerance, 'covariance_modified': False}


def spread_path(model, observations):
    """The same h-1-transition mean recurrence; future observations never enter."""
    z = model.encoder.encode(observations)
    state = z.copy()
    means = []
    for _ in range(12):
        means.append(state @ model.dynamics.G[0]+model.dynamics.d[0])
        state = state @ model.dynamics.F.T+model.dynamics.b
    means = np.stack(means, axis=-1)
    for h in (1, 4, 12):
        np.testing.assert_allclose(means[..., h-1], model.dynamics.forecast(z, h)[..., 0], rtol=1e-13, atol=1e-12)
    finite(means)
    return means


def paired_residuals(model, observations):
    """(N,84,3) [u_next,e_next], with current z at origins 3..86 only."""
    z = model.encoder.encode(observations)
    u = z[:, 1:]-model.dynamics.rollout(z[:, :-1], 1)
    e = observations[:, ORIGINS[:-1]+1, 0]-model.dynamics.forecast(z[:, :-1], 1)[..., 0]
    residuals = np.concatenate((u, e[..., None]), axis=-1)
    finite(residuals, z)
    return residuals, z[:, :-1]


def second_moment(errors):
    errors = np.asarray(errors, dtype=np.float64)
    errors = errors.reshape(-1, errors.shape[-1])
    finite(errors)
    matrix = errors.T @ errors/len(errors)
    matrix = (matrix+matrix.T)/2
    covariance_info(matrix)
    return matrix


def residual_noise_map(F, g, weeks=12):
    """Row h maps independent [u_j(2), e_j] blocks to spread error at week h+1."""
    F, g = np.asarray(F, dtype=np.float64), np.asarray(g, dtype=np.float64)
    if F.shape != (2, 2) or g.shape != (2,) or not isinstance(weeks, int) or weeks < 1:
        raise ValueError('Expected 2x2 F, length-two g and positive integer weeks')
    finite(F, g)
    matrix = np.zeros((weeks, 3*weeks))
    for h in range(weeks):
        matrix[h, 3*h+2] = 1.
        for j in range(h):
            matrix[h, 3*j:3*j+2] = g @ np.linalg.matrix_power(F, h-1-j)
    return matrix


def propagate_covariance(F, g, joint, weeks=12):
    if np.shape(joint) != (3, 3):
        raise ValueError('Expected joint [u1,u2,e] covariance')
    covariance_info(joint)
    matrix = residual_noise_map(F, g, weeks)
    covariance = matrix @ np.kron(np.eye(weeks), joint) @ matrix.T
    covariance = (covariance+covariance.T)/2
    covariance_info(covariance)
    return covariance


@dataclass(frozen=True)
class ResidualLaw:
    joint_covariance: np.ndarray
    residual_mean: np.ndarray
    propagated_spread_covariance: np.ndarray
    direct_spread_second_moment: np.ndarray


def fit_residual_law(model, observations):
    """Exactly one centered joint covariance and one uncentered direct moment."""
    residuals, _ = paired_residuals(model, observations)
    flat = residuals.reshape(-1, 3)
    mean = flat.mean(axis=0)
    joint = second_moment(flat-mean)
    means = spread_path(model, observations)
    realized = np.stack([observations[:, ORIGINS+h, 0] for h in range(1, 13)], axis=-1)
    direct = second_moment(realized-means)
    propagated = propagate_covariance(model.dynamics.F, model.dynamics.G[0], joint)
    return ResidualLaw(joint, mean, propagated, direct)


def pearson_columns(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    a, b = a-a.mean(axis=0), b-b.mean(axis=0)
    denominator = np.sqrt(np.sum(a*a, axis=0)[:, None]*np.sum(b*b, axis=0)[None, :])
    numerator = a.T @ b
    return [[float(numerator[i, j]/denominator[i, j]) if denominator[i, j] > 0 else None
             for j in range(b.shape[1])] for i in range(a.shape[1])]


def residual_diagnostics(model, observations):
    residuals, current = paired_residuals(model, observations)
    flat = residuals.reshape(-1, 3)
    centered = flat-flat.mean(axis=0)
    covariance = centered.T @ centered/len(flat)
    lag = pearson_columns(residuals[:, :-1], residuals[:, 1:])
    return {'paired_origins_per_history': 84, 'lag_pairs_per_history': 83,
            'residual_means': flat.mean(axis=0).tolist(), 'contemporaneous_centered_covariance': covariance.tolist(),
            'contemporaneous_correlation': pearson_columns(residuals, residuals),
            'lag_one_pearson_per_coordinate': [lag[j][j] for j in range(3)],
            'correlation_residual_with_current_z': pearson_columns(residuals, current),
            'coordinate_order': ['u1', 'u2', 'spread_residual_bp'],
            'correlation_convention': 'pooled Pearson; lag pairs only within histories; undefined -> null'}


def gaussian_score(mean, variance, realized):
    """Return summary and individual NLLs; only scalar predictive variance is floored."""
    variance = float(variance)
    finite(mean, variance, realized)
    applied = variance < VARIANCE_FLOOR
    used = max(variance, VARIANCE_FLOOR)
    error = realized-mean
    nll = .5*(np.log(2*np.pi*used)+error**2/used)
    finite(nll)
    return {'coverage_90': float(np.mean(abs(error) <= NORMAL_90*np.sqrt(used))),
            'average_width': float(2*NORMAL_90*np.sqrt(used)), 'gaussian_nll': float(np.mean(nll)),
            'variance_before_floor': variance, 'variance_used': used,
            'scalar_floor_applied': bool(applied), 'predictions_affected_by_floor': int(error.size) if applied else 0}, nll


def feasibility_gate(coverages, differences):
    coverage, differences = np.asarray(coverages, dtype=float), np.asarray(differences, dtype=float)
    if coverage.shape != (3,) or differences.shape != (3,):
        raise ValueError('Expected h1/h4/h12 metrics')
    if not np.isfinite(coverage).all() or not np.isfinite(differences).all():
        return {'available': False, 'passed': False}
    criteria = {'all_coverages_in_0_85_0_95': bool(np.all((coverage >= .85) & (coverage <= .95))),
                'h12_nll_excess_at_most_0_01': bool(differences[-1] <= .01)}
    return {'available': True, 'passed': all(criteria.values()), 'criteria': criteria,
            'coverages_h1_h4_h12': coverage.tolist(), 'nll_differences_h1_h4_h12': differences.tolist()}


def paired_nll_bootstrap(differences):
    differences = np.asarray(differences, dtype=np.float64)
    if differences.shape != (3, 75, 85):
        raise ValueError('All three roots and 75x85 paired differences required')
    finite(differences)
    per_history = differences.mean(axis=2)
    indices = np.random.Generator(np.random.PCG64(120)).integers(0, 75, (2000, 75))
    medians = np.median(per_history[:, indices].mean(axis=2), axis=0)
    interval = np.quantile(medians, [.025, .975], method='linear')
    return {'available': True, 'median_h12_nll_difference': float(np.median(differences.mean(axis=(1, 2)))),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 120, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'same whole histories for all fixed roots/methods; median paired mean NLL difference within draw',
            'quantile_method': 'linear', 'unit': 'nats per observation'}

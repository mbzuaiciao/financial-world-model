"""EXP-009: one triangular threshold world and one quadratic approximation.

Simulator/analytical truth are separate from observation-only feature fitting.
"""
from dataclasses import dataclass
from math import erfc, exp, pi, sqrt

import numpy as np

from .baselines import fit_affine_ols
from .latent_dynamics import adjacent_pairs, native_affine
from .sample_efficiency import require_finite_arrays
from .simulator import C, H, Q, R, Histories

BURN_IN = 400


def mean_step(states):
    """One conditional step; iterating this is NOT a stochastic conditional path."""
    states = np.asarray(states, dtype=np.float64)
    f, l = states[..., 0], states[..., 1]
    return np.stack((.95*f+.20*l+.30*np.maximum(l-1, 0), .50*l), axis=-1)


def generate_histories(n_histories, n_observations, *, seed):
    """l0 draw, f0=0, 400 process-only steps, then measurement/process timing."""
    for name, value, minimum in (('n_histories', n_histories, 1),
                                 ('n_observations', n_observations, 1), ('seed', seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f'{name} must be an integer')
        if value < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
    states = np.empty((n_histories, n_observations, 2))
    observations = np.empty((n_histories, n_observations, 3))
    process_sd, measurement_sd = np.sqrt(np.diag(Q)), np.sqrt(np.diag(R))
    for i, child in enumerate(np.random.SeedSequence(seed).spawn(n_histories)):
        rng = np.random.Generator(np.random.PCG64(child))
        q = np.array([0., rng.standard_normal()])
        for _ in range(BURN_IN):
            q = mean_step(q)+process_sd*rng.standard_normal(2)
        for t in range(n_observations):
            if t:
                q = mean_step(q)+process_sd*rng.standard_normal(2)
            states[i, t] = q
            observations[i, t] = C+H @ q+measurement_sd*rng.standard_normal(3)
    return Histories(observations, states)


def gaussian_hinge_mean(mu, sigma):
    """E[(X-1)+], X Gaussian; standard-library CDF, deterministic sigma=0."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    require_finite_arrays(mu, sigma)
    if np.any(sigma < 0):
        raise ValueError('Nonnegative standard deviation required')
    result = np.array(np.maximum(mu-1, 0), copy=True)
    positive = sigma > 0
    delta, sd = (mu-1)[positive], sigma[positive]
    alpha = delta/sd
    cdf = np.fromiter((.5*erfc(-float(x)/sqrt(2)) for x in alpha), dtype=float, count=alpha.size)
    density = np.fromiter((exp(-float(x)*float(x)/2)/sqrt(2*pi) for x in alpha), dtype=float, count=alpha.size)
    result[positive] = delta*cdf+sd*density
    return result


def conditional_states(states, horizon):
    """Exact stochastic conditional expectation given true current q; scoring only."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError('Nonnegative integer horizon required')
    states = np.asarray(states, dtype=float)
    f, l0 = states[..., 0].copy(), states[..., 1]
    for j in range(horizon):
        mu = .5**j*l0
        sd = sqrt(1-.5**(2*j))
        f = .95*f+.20*mu+.30*gaussian_hinge_mean(mu, sd)
    return np.stack((f, .5**horizon*l0), axis=-1)


def conditional_response(states, horizon):
    return C+conditional_states(states, horizon) @ H.T


def quadratic_features(features):
    """Linear coordinates then lexicographic i<=j monomials; no true threshold."""
    x = np.asarray(features, dtype=float)
    n = x.shape[-1]
    return np.concatenate((x, np.stack([x[..., i]*x[..., j] for i in range(n) for j in range(i, n)], axis=-1)), axis=-1)


@dataclass(frozen=True)
class QuadraticTransition:
    matrix: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, z):
        x, target = adjacent_pairs(z)
        matrix, intercept = native_affine(fit_affine_ols(quadratic_features(x), target))
        require_finite_arrays(matrix, intercept)
        return cls(matrix, intercept)

    def step(self, z):
        return quadratic_features(z) @ self.matrix.T+self.intercept


def rollout_forecast(z, horizon, step, G, d):
    """Track every intermediate magnitude; return unavailable on nonfinite, no rescue."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Positive integer forecast horizon required')
    current = np.array(z, dtype=float, copy=True)
    maximum = 0.
    for iteration in range(horizon):
        if not np.isfinite(current).all():
            return None, {'finite': False, 'first_nonfinite_transition': iteration,
                          'max_absolute_finite_rolled_coordinate': maximum}
        maximum = max(maximum, float(np.max(np.abs(current))))
        if iteration < horizon-1:
            with np.errstate(over='ignore', invalid='ignore'):
                current = step(current)
    with np.errstate(over='ignore', invalid='ignore'):
        forecast = current @ G.T+d
    if not np.isfinite(forecast).all():
        return None, {'finite': False, 'reason': 'nonfinite predictive readout',
                      'max_absolute_finite_rolled_coordinate': maximum}
    return forecast, {'finite': True, 'max_absolute_rolled_coordinate': maximum,
                      'transitions': horizon-1, 'includes_initial_and_all_intermediate_coordinates': True}


def primary_gate(affine, quadratic, finite_all):
    affine, quadratic = np.asarray(affine, dtype=float), np.asarray(quadratic, dtype=float)
    if (affine.shape != (3,) or quadratic.shape != (3,) or not finite_all
            or not np.isfinite(affine).all() or not np.isfinite(quadratic).all()
            or np.any(affine <= 0) or np.any(quadratic < 0)):
        return {'available': False, 'passed': False, 'reason': 'failed/nonfinite forecasts or invalid h1/4/12 errors'}
    ratios = quadratic/affine
    # Equivalent closed boundaries avoid subtraction roundoff at 5% exactly.
    return {'available': True, 'passed': bool(ratios[2] <= .95 and ratios[1] <= 1.05),
            'finite_all_forecasts': True, 'ratios_h1_h4_h12': ratios.tolist(),
            'h12_relative_reduction': float(1-ratios[2]),
            'h12_reduction_at_least_5_percent': bool(ratios[2] <= .95),
            'h4_ratio_at_most_1_05': bool(ratios[1] <= 1.05)}


def paired_bootstrap(quadratic_errors, affine_errors):
    a, b = np.asarray(quadratic_errors), np.asarray(affine_errors)
    if a.shape != (75, 85) or b.shape != (75, 85):
        raise ValueError('Expected paired 75 histories x 85 origins')
    require_finite_arrays(a, b)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if scale == 0:
        raise ValueError('Undefined zero reference error')
    a, b = (np.sum((e/scale)**2, axis=1) for e in (a, b))
    if np.any(b <= 0):
        raise ValueError('Undefined reference error in possible bootstrap draw')
    indices = np.random.Generator(np.random.PCG64(128)).integers(0, 75, (2000, 75))
    values = 1-np.sqrt(a[indices].sum(axis=1)/b[indices].sum(axis=1))
    interval = np.quantile(values, [.025, .975], method='linear')
    return {'available': True, 'relative_reduction': float(1-np.sqrt(a.sum()/b.sum())),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 128, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'paired whole histories; pooled RMSE per draw; linear percentiles',
            'uncertainty': 'test-sample only, conditional on fixed training and simulator'}

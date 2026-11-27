"""EXP-006 observation-only linear Gaussian EM, float64 NumPy, fixed budget."""
from dataclasses import dataclass

import numpy as np

FLOOR = 1e-6
UPDATES = 30
NORMAL_90 = 1.6448536269514722


def finite(*arrays):
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite state-space calculation; no restart')


def sym(matrix):
    return (matrix+matrix.T)/2


def covariance_floor(matrix):
    finite(matrix)
    values, vectors = np.linalg.eigh(sym(matrix))
    result = sym((vectors*np.maximum(values, FLOOR)) @ vectors.T)
    return result, {'eigenvalues_floored': int(np.sum(values < FLOOR)),
                    'minimum_before': float(values.min()), 'minimum_after': float(np.linalg.eigvalsh(result).min())}


@dataclass(frozen=True)
class GaussianSSM:
    F: np.ndarray
    D: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    m0: np.ndarray
    P0: np.ndarray

    def record(self):
        return {name: value.tolist() for name, value in vars(self).items()}


def initialize(observations):
    """Standardized observations only; PCA scores, zero-intercept transition."""
    y = np.asarray(observations, dtype=np.float64)
    finite(y)
    c = y.mean(axis=(0, 1))
    _, _, vt = np.linalg.svd((y-c).reshape(-1, y.shape[-1]), full_matrices=False)
    D = vt[:2].T.copy()
    for j in range(2):
        if D[np.argmax(np.abs(D[:, j])), j] < 0:
            D[:, j] *= -1
    scores = (y-c) @ D
    previous, following = scores[:, :-1].reshape(-1, 2), scores[:, 1:].reshape(-1, 2)
    F = np.linalg.lstsq(previous, following, rcond=None)[0].T
    residual = following-previous @ F.T
    measurement = (y-c-scores @ D.T).reshape(-1, y.shape[-1])
    m0 = scores[:, 0].mean(axis=0)
    initial = scores[:, 0]-m0
    floors = {}
    Q, floors['Q'] = covariance_floor(residual.T @ residual/len(residual))
    R, floors['R'] = covariance_floor(measurement.T @ measurement/len(measurement))
    P0, floors['P0'] = covariance_floor(initial.T @ initial/len(initial))
    model = GaussianSSM(F, D, c, Q, R, m0, P0)
    finite(*vars(model).values())
    return model, floors


@dataclass(frozen=True)
class FilterResult:
    mean: np.ndarray  # N,T,k
    covariance: np.ndarray  # T,k,k; shared timing/prior across histories
    predicted_mean: np.ndarray
    predicted_covariance: np.ndarray
    log_likelihood: float


def kalman_filter(model, observations):
    """Update first observation from m0,P0; no smoothing/flooring in inference."""
    y = np.asarray(observations, dtype=np.float64)
    finite(y, *vars(model).values())
    n, t_count, p = y.shape
    k = len(model.m0)
    means, predicted_means = np.empty((n, t_count, k)), np.empty((n, t_count, k))
    covariances, predicted_covariances = np.empty((t_count, k, k)), np.empty((t_count, k, k))
    mean, covariance = np.broadcast_to(model.m0, (n, k)).copy(), model.P0.copy()
    likelihood = 0.
    for t in range(t_count):
        if t:
            mean = mean @ model.F.T
            covariance = sym(model.F @ covariance @ model.F.T+model.Q)
        predicted_means[:, t], predicted_covariances[t] = mean, covariance
        innovation = y[:, t]-mean @ model.D.T-model.c
        S = sym(model.D @ covariance @ model.D.T+model.R)
        chol = np.linalg.cholesky(S)
        whitened = np.linalg.solve(chol, innovation.T)
        likelihood -= .5*(n*(p*np.log(2*np.pi)+2*np.log(np.diag(chol)).sum())+np.sum(whitened**2))
        gain = np.linalg.solve(S, model.D @ covariance).T
        mean = mean+innovation @ gain.T
        residual_map = np.eye(k)-gain @ model.D
        covariance = sym(residual_map @ covariance @ residual_map.T+gain @ model.R @ gain.T)
        finite(mean, covariance, likelihood)
        means[:, t], covariances[t] = mean, covariance
    return FilterResult(means, covariances, predicted_means, predicted_covariances, float(likelihood))


def rts_smooth(model, filtered):
    """Training only. lag[t] = Cov(x_(t+1),x_t | all training observations)."""
    means, covariances = filtered.mean.copy(), filtered.covariance.copy()
    lag = np.empty_like(covariances[:-1])
    for t in range(len(covariances)-2, -1, -1):
        gain = np.linalg.solve(filtered.predicted_covariance[t+1], model.F @ filtered.covariance[t]).T
        means[:, t] += (means[:, t+1]-filtered.predicted_mean[:, t+1]) @ gain.T
        covariances[t] = sym(filtered.covariance[t]+gain @ (covariances[t+1]-filtered.predicted_covariance[t+1]) @ gain.T)
        lag[t] = covariances[t+1] @ gain.T
    finite(means, covariances, lag)
    return means, covariances, lag


def m_step(observations, means, covariances, lag):
    """Expected complete-data residual moments; lag orientation next x previous."""
    y = np.asarray(observations, dtype=np.float64)
    n, t_count, p = y.shape
    k = means.shape[-1]
    previous, following = means[:, :-1].reshape(-1, k), means[:, 1:].reshape(-1, k)
    S00 = previous.T @ previous+n*covariances[:-1].sum(axis=0)
    S11 = following.T @ following+n*covariances[1:].sum(axis=0)
    S10 = following.T @ previous+n*lag.sum(axis=0)
    F = np.linalg.solve(S00, S10.T).T
    Q = (S11-S10 @ F.T-F @ S10.T+F @ S00 @ F.T)/(n*(t_count-1))
    states, outputs = means.reshape(-1, k), y.reshape(-1, p)
    augmented = np.empty((k+1, k+1))
    augmented[:k, :k] = states.T @ states+n*covariances.sum(axis=0)
    augmented[:k, k] = augmented[k, :k] = states.sum(axis=0)
    augmented[k, k] = n*t_count
    cross = np.column_stack((outputs.T @ states, outputs.sum(axis=0)))
    readout = np.linalg.solve(augmented, cross.T).T
    R = (outputs.T @ outputs-cross @ readout.T-readout @ cross.T+readout @ augmented @ readout.T)/(n*t_count)
    m0 = means[:, 0].mean(axis=0)
    centered = means[:, 0]-m0
    P0 = covariances[0]+centered.T @ centered/n
    floors = {}
    Q, floors['Q'] = covariance_floor(Q)
    R, floors['R'] = covariance_floor(R)
    P0, floors['P0'] = covariance_floor(P0)
    model = GaussianSSM(F, readout[:, :k], readout[:, k], Q, R, m0, P0)
    finite(*vars(model).values())
    return model, floors


def fit_em(standardized_observations, progress):
    """Exactly 30 updates, one initializer. Callback retains partial/failing fits."""
    model, floors = initialize(standardized_observations)
    trace = {'initial_parameters': model.record(), 'parameters': model.record(), 'updates_completed': 0,
             'log_likelihood': [], 'covariance_floors': [floors], 'decreases': []}
    try:
        filtered = kalman_filter(model, standardized_observations)
    except Exception:
        progress(trace)
        raise
    trace['log_likelihood'].append(filtered.log_likelihood)
    progress(trace)
    for update in range(1, UPDATES+1):
        moments = rts_smooth(model, filtered)
        model, floors = m_step(standardized_observations, *moments)
        trace['parameters'] = model.record()
        trace['covariance_floors'].append(floors)
        trace['updates_completed'] = update
        filtered = kalman_filter(model, standardized_observations)
        delta = filtered.log_likelihood-trace['log_likelihood'][-1]
        trace['log_likelihood'].append(filtered.log_likelihood)
        if delta < 0:
            trace['decreases'].append({'update': update, 'change': delta, 'magnitude': -delta})
        progress(trace)
    return model


def causal_window_posterior(model, windows):
    if windows.shape[-2:] != (4, model.D.shape[0]):
        raise ValueError('Causal evaluation requires exactly four observations')
    shape = windows.shape[:-2]
    filtered = kalman_filter(model, windows.reshape(-1, 4, model.D.shape[0]))
    return filtered.mean[:, -1].reshape(*shape, len(model.m0)), filtered.covariance[-1]


def forecast(model, mean, covariance, horizon):
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('Positive integer forecast horizon required')
    mean, covariance = mean.copy(), covariance.copy()
    for _ in range(horizon):
        mean = mean @ model.F.T
        covariance = sym(model.F @ covariance @ model.F.T+model.Q)
    return mean @ model.D.T+model.c, sym(model.D @ covariance @ model.D.T+model.R)


def gaussian_spread_score(prediction, variance, realized):
    finite(prediction, variance, realized)
    if np.any(np.asarray(variance) <= 0):
        raise ValueError('Positive predictive variance required')
    error, sd = realized-prediction, np.sqrt(variance)
    return {'marginal_90_coverage': float(np.mean(np.abs(error) <= NORMAL_90*sd)),
            'average_width_bp': float(np.mean(np.broadcast_to(2*NORMAL_90*sd, error.shape))),
            'marginal_gaussian_nll_native_bp': float(np.mean(.5*(np.log(2*np.pi*variance)+error**2/variance)))}


def mean_gate(F, errors, reference):
    errors, reference = np.asarray(errors, dtype=float), np.asarray(reference, dtype=float)
    if errors.shape != (3,) or reference.shape != (3,):
        raise ValueError('Three horizons required')
    if not all(np.isfinite(x).all() for x in (F, errors, reference)) or np.any(reference <= 0) or np.any(errors < 0):
        return {'available': False, 'passed': False}
    radius = float(max(abs(np.linalg.eigvals(F))))
    criteria = {'stable': radius < 1, 'h1_reduction_at_least_5_percent': bool(errors[0] <= .95*reference[0]),
                'h4_within_1_25': bool(errors[1] <= 1.25*reference[1]), 'h12_within_1_25': bool(errors[2] <= 1.25*reference[2])}
    return {'available': True, 'passed': all(criteria.values()), 'criteria': criteria,
            'conditional_ratios_h1_h4_h12': (errors/reference).tolist(), 'h1_relative_reduction': float(1-errors[0]/reference[0])}


def uncertainty_gate(coverages):
    values = np.asarray(coverages, dtype=float)
    return bool(values.shape == (3,) and np.isfinite(values).all() and np.all((values >= .85) & (values <= .95)))


def paired_mean_bootstrap(model_errors, reference_errors):
    a, b = np.asarray(model_errors), np.asarray(reference_errors)
    if a.shape != (3, 75, 85) or b.shape != (3, 75, 85):
        raise ValueError('All three roots, 75 histories, 85 origins required')
    finite(a, b)
    a, b = np.sum(a*a, axis=2), np.sum(b*b, axis=2)
    if np.any(b.sum(axis=1) <= 0):
        raise ValueError('Reference RMSE must be positive')
    indices = np.random.Generator(np.random.PCG64(118)).integers(0, 75, (2000, 75))
    medians = np.median(1-np.sqrt(a[:, indices].sum(axis=2)/b[:, indices].sum(axis=2)), axis=0)
    interval = np.quantile(medians, [.025, .975], method='linear')
    return {'available': True, 'median_relative_reduction': float(np.median(1-np.sqrt(a.sum(axis=1)/b.sum(axis=1)))),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 118, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'same paired whole histories for all roots/methods; within-draw median paired reduction',
            'quantile_method': 'linear'}

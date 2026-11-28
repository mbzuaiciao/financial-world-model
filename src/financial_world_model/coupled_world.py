"""EXP-008's single directed world; Phase I generator and learner stay intact."""
import numpy as np

from .baselines import kalman_predict, kalman_update
from .latent_dynamics import native_affine, spectrum
from .sample_efficiency import require_finite_arrays
from .simulator import C, H, Q, R, Histories

A = np.array([[.95, .20], [0., .50]])
A.setflags(write=False)


def stationary_covariance():
    """vec_F(ASA^T)=(A kron A)vec_F(S); column-major throughout."""
    S = np.linalg.solve(np.eye(4)-np.kron(A, A), Q.reshape(4, order='F')).reshape(2, 2, order='F')
    np.testing.assert_allclose(S, S.T, atol=1e-14, rtol=0)
    np.linalg.cholesky(S)
    np.testing.assert_allclose(S-A @ S @ A.T-Q, 0, atol=1e-14, rtol=0)
    return S


def generate_histories(n_histories, n_observations, *, seed):
    """Same spawned PCG64 draw order/timing as Phase I; only A and q0 differ."""
    for name, value, minimum in (('n_histories', n_histories, 1),
                                 ('n_observations', n_observations, 1), ('seed', seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f'{name} must be an integer')
        if value < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
    L = np.linalg.cholesky(stationary_covariance())
    states = np.empty((n_histories, n_observations, 2))
    observations = np.empty((n_histories, n_observations, 3))
    for i, child in enumerate(np.random.SeedSequence(seed).spawn(n_histories)):
        rng = np.random.Generator(np.random.PCG64(child))
        states[i, 0] = L @ rng.standard_normal(2)
        observations[i, 0] = C+H @ states[i, 0]+np.sqrt(np.diag(R))*rng.standard_normal(3)
        for t in range(1, n_observations):
            states[i, t] = A @ states[i, t-1]+np.sqrt(np.diag(Q))*rng.standard_normal(2)
            observations[i, t] = C+H @ states[i, t]+np.sqrt(np.diag(R))*rng.standard_normal(3)
    return Histories(observations, states)


def conditional_response(states, horizon):
    """Evaluation/analytical use only, never called by the observation-only learner."""
    return C+np.asarray(states) @ (H @ np.linalg.matrix_power(A, horizon)).T


def coupled_filter(windows):
    windows = np.asarray(windows)
    if windows.shape[-2:] != (4, 3):
        raise ValueError('Expected four observations with three channels')
    mean, covariance = np.zeros(windows.shape[:-2]+(2,)), stationary_covariance()
    for step in range(4):
        if step:
            mean, covariance = kalman_predict(mean, covariance, A, Q)
        mean, covariance = kalman_update(mean, covariance, windows[..., step, :], H, R, C)
    return mean, covariance


def align_dynamics(F, b, probe):
    """Supervised diagnostic only: q_hat=B z+a, no pseudo-inverse fallback."""
    B, a = native_affine(probe)
    require_finite_arrays(F, b, B, a)
    condition = np.linalg.cond(B)
    if not np.isfinite(condition) or condition > 100:
        return {'available': False, 'passed': False,
                'condition_number': float(condition) if np.isfinite(condition) else None,
                'reason': 'singular or condition number >100; no replacement'}
    aligned = np.linalg.solve(B.T, (B @ F).T).T
    intercept = B @ b+a-aligned @ a
    errors = aligned-A
    return {'available': True, 'passed': bool(.15 <= aligned[0, 1] <= .25 and abs(aligned[1, 0]) <= .05),
            'condition_number': float(condition), 'matrix': aligned.tolist(),
            'intercept': intercept.tolist(), 'signed_errors_relative_to_A_c': errors.tolist(),
            'spectrum': spectrum(aligned)}


def forecast_gate(F, recursive, correct):
    recursive, correct = np.asarray(recursive), np.asarray(correct)
    require_finite_arrays(F, recursive, correct)
    if recursive.shape != (3,) or correct.shape != (3,) or np.any(correct <= 0) or np.any(recursive < 0):
        raise ValueError('Expected valid h1/4/12 RMSE vectors')
    ratios = recursive/correct
    stable = spectrum(F)['stable']
    return {'passed': bool(stable and np.all(ratios <= 1.25)), 'stable': stable,
            'ratios_h1_h4_h12': ratios.tolist(), 'each_ratio_at_most_1_25': (ratios <= 1.25).tolist()}


def paired_bootstrap(recursive_errors, misspecified_errors):
    a, b = np.asarray(recursive_errors), np.asarray(misspecified_errors)
    if a.shape != (75, 85) or b.shape != (75, 85):
        raise ValueError('Expected paired 75 histories x 85 origins')
    require_finite_arrays(a, b)
    a, b = (np.sum(e**2, axis=1) for e in (a, b))
    if np.any(b <= 0):
        raise ValueError('Undefined reference RMSE in possible bootstrap draw')
    indices = np.random.Generator(np.random.PCG64(124)).integers(0, 75, (2000, 75))
    values = 1-np.sqrt(a[indices].sum(axis=1)/b[indices].sum(axis=1))
    interval = np.quantile(values, [.025, .975], method='linear')
    return {'relative_reduction': float(1-np.sqrt(a.sum()/b.sum())),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 124, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'paired whole histories; pooled RMSE per draw; linear percentiles',
            'uncertainty': 'test-sample only conditional on fixed training and simulator; structural mismatch contrast'}

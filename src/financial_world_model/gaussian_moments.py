"""EXP-010 analytical Gaussian closure around an unchanged quadratic mean map."""
from dataclasses import dataclass

import numpy as np

from .sample_efficiency import require_finite_arrays


def covariance_check(covariance):
    """Symmetrize, validate numerical PSD; never alter/floor/project eigenvalues."""
    P = np.asarray(covariance, dtype=float)
    if P.ndim < 2 or P.shape[-1] != P.shape[-2] or not np.isfinite(P).all():
        return None, {'valid': False, 'reason': 'nonfinite or nonsquare covariance'}
    P = (P+P.swapaxes(-1, -2))/2
    if not np.isfinite(P).all():
        return None, {'valid': False, 'reason': 'nonfinite symmetrized covariance'}
    eigenvalues = np.linalg.eigvalsh(P)
    tolerance = 100*np.finfo(float).eps*P.shape[-1]*np.maximum(1., np.max(np.abs(eigenvalues), axis=-1))
    valid = bool(np.all(eigenvalues[..., 0] >= -tolerance))
    return P if valid else None, {'valid': valid, 'minimum_eigenvalue': float(eigenvalues.min()),
        'maximum_psd_roundoff_tolerance': float(np.max(tolerance)),
        'negative_eigenvalues_within_roundoff': int(np.sum((eigenvalues < 0) & (eigenvalues >= -tolerance[..., None]))),
        'reason': None if valid else 'materially negative covariance eigenvalue'}


@dataclass(frozen=True)
class GaussianQuadratic:
    a: np.ndarray
    B: np.ndarray
    b: np.ndarray

    @classmethod
    def from_transition(cls, quadratic):
        # phi=[z1,z2,z1²,z1*z2,z2²]; symmetric cross entries sum twice.
        B = np.zeros((2, 2, 2))
        B[:, 0, 0], B[:, 1, 1] = quadratic.matrix[:, 2], quadratic.matrix[:, 4]
        B[:, 0, 1] = B[:, 1, 0] = quadratic.matrix[:, 3]/2
        return cls(quadratic.matrix[:, :2].copy(), B, quadratic.intercept.copy())

    def step(self, m, P, V):
        """Exact first two output moments for a Gaussian input; batched states."""
        point = m @ self.a.T+np.einsum('iab,...a,...b->...i', self.B, m, m)+self.b
        mean = point+np.einsum('iab,...ba->...i', self.B, P)
        J = self.a+2*np.einsum('iab,...b->...ia', self.B, m)
        linear = np.einsum('...ia,...ab,...jb->...ij', J, P, J)
        BP = np.einsum('iab,...bc->...iac', self.B, P)
        quadratic = 2*np.einsum('...iab,...jba->...ij', BP, BP)
        covariance = linear+quadratic+V
        return mean, (covariance+covariance.swapaxes(-1, -2))/2


def residual_diagnostics(z, quadratic):
    """Within-history t3..86 innovations; covariance is descriptive off train."""
    residual = z[:, 1:]-quadratic.step(z[:, :-1])
    require_finite_arrays(residual)
    rows = residual.reshape(-1, 2)
    mean = rows.mean(axis=0)
    centered = rows-mean
    V = centered.T @ centered/len(rows)
    V, psd = covariance_check(V)
    if not psd['valid']:
        raise ValueError(f'Invalid residual covariance: {psd}')
    correlations = []
    for j in range(2):
        x, y = residual[:, :-1, j].ravel(), residual[:, 1:, j].ravel()
        x, y = x-x.mean(), y-y.mean()
        denominator = np.sqrt((x @ x)*(y @ y))
        correlations.append(float(x @ y/denominator) if denominator else None)
    return V, {'mean': mean.tolist(), 'covariance': V.tolist(), 'eigenvalues': np.linalg.eigvalsh(V).tolist(),
               'psd_check': psd, 'lag_one_correlations': correlations, 'rows': len(rows),
               'residuals_per_history': residual.shape[1], 'lag_pairs_per_history': residual.shape[1]-1,
               'convention': 'centered population covariance; pooled Pearson within-history lag pairs'}


def closure_forecast(z, horizon, gaussian, V, G, d):
    """P0=0; h-1 moment updates then identical predictive readout. No sampling."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Positive integer horizon required')
    m = np.array(z, dtype=float, copy=True)
    P = np.zeros(m.shape+(m.shape[-1],))
    diagnostics = {'valid': True, 'transitions': horizon-1, 'initial_covariance_zero': True,
                   'max_absolute_mean_per_coordinate': [0., 0.], 'max_covariance_trace': 0.,
                   'minimum_covariance_eigenvalue': 0., 'maximum_psd_roundoff_tolerance': 0.,
                   'negative_eigenvalues_within_roundoff': 0}
    V, check = covariance_check(V)
    if not check['valid']:
        return None, {**diagnostics, 'valid': False, 'reason': 'invalid innovation covariance', 'covariance_check': check}
    for step in range(horizon):
        if not np.isfinite(m).all():
            return None, {**diagnostics, 'valid': False, 'failed_after_transitions': step, 'reason': 'nonfinite propagated mean'}
        P, check = covariance_check(P)
        if not check['valid']:
            return None, {**diagnostics, 'valid': False, 'failed_after_transitions': step, 'covariance_check': check,
                          'reason': 'invalid propagated covariance'}
        axes = tuple(range(m.ndim-1))
        diagnostics['max_absolute_mean_per_coordinate'] = np.maximum(diagnostics['max_absolute_mean_per_coordinate'], np.max(np.abs(m), axis=axes)).tolist()
        diagnostics['max_covariance_trace'] = max(diagnostics['max_covariance_trace'], float(np.trace(P, axis1=-2, axis2=-1).max()))
        diagnostics['minimum_covariance_eigenvalue'] = min(diagnostics['minimum_covariance_eigenvalue'], check['minimum_eigenvalue'])
        diagnostics['maximum_psd_roundoff_tolerance'] = max(diagnostics['maximum_psd_roundoff_tolerance'], check['maximum_psd_roundoff_tolerance'])
        diagnostics['negative_eigenvalues_within_roundoff'] += check['negative_eigenvalues_within_roundoff']
        if step < horizon-1:
            with np.errstate(over='ignore', invalid='ignore'):
                m, P = gaussian.step(m, P, V)
    with np.errstate(over='ignore', invalid='ignore'):
        prediction = m @ G.T+d
    if not np.isfinite(prediction).all():
        return None, {**diagnostics, 'valid': False, 'reason': 'nonfinite predictive readout'}
    diagnostics['mean_absolute_final_mean_per_coordinate'] = np.mean(np.abs(m), axis=tuple(range(m.ndim-1))).tolist()
    diagnostics['mean_final_covariance_trace'] = float(np.trace(P, axis1=-2, axis2=-1).mean())
    return prediction, diagnostics


def decisions(closure, point, affine, finite_all):
    values = [np.asarray(x, dtype=float) for x in (closure, point, affine)]
    if (not finite_all or any(x.shape != (3,) or not np.isfinite(x).all() for x in values)
            or np.any(values[0] < 0) or any(np.any(x <= 0) for x in values[1:])):
        failure = {'available': False, 'passed': False, 'reason': 'invalid/nonfinite forecasts or errors'}
        return {'mechanistic': failure.copy(), 'practical': failure.copy()}
    result = {}
    for name, denominator, threshold in (('mechanistic', values[1], .75), ('practical', values[2], .95)):
        ratios = values[0]/denominator
        result[name] = {'available': True, 'passed': bool(ratios[2] <= threshold and ratios[1] <= 1.05),
                        'finite_all_forecasts': True, 'ratios_h1_h4_h12': ratios.tolist(),
                        'h12_relative_reduction': float(1-ratios[2]),
                        'h12_threshold_satisfied': bool(ratios[2] <= threshold), 'h4_ratio_at_most_1_05': bool(ratios[1] <= 1.05)}
    return result


def paired_bootstrap(closure_errors, point_errors):
    a, b = np.asarray(closure_errors), np.asarray(point_errors)
    if a.shape != (75, 85) or b.shape != (75, 85):
        raise ValueError('Expected paired 75 histories x 85 origins')
    require_finite_arrays(a, b)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if not scale:
        raise ValueError('Undefined zero reference error')
    a, b = (np.sum((e/scale)**2, axis=1) for e in (a, b))
    if np.any(b <= 0):
        raise ValueError('Undefined reference error in possible draw')
    indices = np.random.Generator(np.random.PCG64(130)).integers(0, 75, (2000, 75))
    values = 1-np.sqrt(a[indices].sum(axis=1)/b[indices].sum(axis=1))
    interval = np.quantile(values, [.025, .975], method='linear')
    return {'available': True, 'relative_reduction': float(1-np.sqrt(a.sum()/b.sum())),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 130, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'paired whole histories; pooled RMSE each draw; linear percentiles',
            'uncertainty': 'test-sample only conditional on fixed training/world'}

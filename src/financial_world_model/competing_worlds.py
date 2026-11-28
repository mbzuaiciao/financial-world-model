"""EXP-013 fixed candidate predictions and causal predictive-likelihood weights."""
from dataclasses import dataclass

import numpy as np

from .baselines import HORIZONS
from .gaussian_moments import GaussianQuadratic, closure_forecast, residual_diagnostics
from .reliability_monitor import MONITORED_ORIGINS, one_step_residuals, positive_definite
from .sample_efficiency import fit_budget, require_finite_arrays
from .threshold_world import QuadraticTransition

CANDIDATES = ('A', 'B', 'C')


@dataclass(frozen=True)
class Candidate:
    model: object
    covariance: np.ndarray
    quadratic: object = None
    V: object = None

    @classmethod
    def fit(cls, observations, nonlinear=False):
        """Training observations only; nonlinear class supplied by experimental design."""
        model = fit_budget(observations)
        quadratic, V, latent = None, None, None
        if nonlinear:
            z = model.encoder.encode(observations)
            quadratic = QuadraticTransition.fit(z)
            V, latent = residual_diagnostics(z, quadratic)
            # The fitted innovation matrix must be strictly PD; P0 remains zero.
            require_finite_arrays(V)
            np.linalg.cholesky(V)
            if np.linalg.eigvalsh(V).min() <= 0:
                raise ValueError('Non-PD latent innovation covariance')
        rows = one_step_residuals(observations, model).reshape(-1, 3)
        mean = rows.mean(axis=0)
        centered = rows-mean
        covariance = centered.T @ centered/len(rows)
        positive_definite(covariance)
        for item in (model.encoder, model.rrr, model.dynamics, *model.direct.values(), *model.raw.values(), quadratic):
            if item is not None:
                for array in vars(item).values():
                    if isinstance(array, np.ndarray):
                        array.setflags(write=False)
        for array in (covariance, V):
            if array is not None:
                array.setflags(write=False)
        return cls(model, covariance, quadratic, V), {
            'residual_rows': len(rows), 'residual_mean_native': mean.tolist(),
            'covariance_eigenvalues': np.linalg.eigvalsh(covariance).tolist(),
            'covariance_condition_number': float(np.linalg.cond(covariance)),
            'latent_residual_diagnostics': latent}

    def forecast(self, observations):
        z = self.model.encoder.encode(observations, MONITORED_ORIGINS)
        predictions, diagnostics = {}, {}
        for h in HORIZONS:
            if self.quadratic is None:
                predictions[h] = self.model.dynamics.forecast(z, h)
                diagnostics[str(h)] = {'valid': True, 'transitions': h-1}
            else:
                predictions[h], diagnostics[str(h)] = closure_forecast(
                    z, h, GaussianQuadratic.from_transition(self.quadratic), self.V,
                    self.model.dynamics.G, self.model.dynamics.d)
                if not diagnostics[str(h)]['valid']:
                    raise ValueError(f'Failed candidate propagation h{h}: {diagnostics[str(h)]}')
            require_finite_arrays(predictions[h])
        return predictions, diagnostics


def gaussian_log_scores(residuals, covariance):
    """Zero-mean scoring law; centered fitted covariance, no residual mean correction."""
    positive_definite(covariance)
    L = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(L, residuals.reshape(-1, 3).T).T
    energy = np.sum(whitened**2, axis=1).reshape(residuals.shape[:-1])
    scores = -.5*(3*np.log(2*np.pi)+2*np.log(np.diag(L)).sum()+energy)
    require_finite_arrays(scores)
    return scores


def normalize_log_scores(scores):
    """Equal priors; stable log-sum-exp on the candidate axis, no temperature."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape[-1] != 3:
        raise ValueError('Expected A/B/C scores')
    require_finite_arrays(scores)
    shifted = scores-scores.max(axis=-1, keepdims=True)
    log_weights = shifted-np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    weights = np.exp(log_weights)
    require_finite_arrays(weights, log_weights)
    return weights, log_weights


def rolling_weights(observations, candidates):
    """At t15..87 use exactly k=t-12..t-1 (outcomes resolved through y_t)."""
    logs = np.stack([gaussian_log_scores(
        one_step_residuals(observations, c.model, np.arange(3, 87)), c.covariance)
        for c in candidates], axis=-1)
    sums = np.stack([logs[:, i:i+12].sum(axis=1) for i in range(73)], axis=1)
    weights, log_weights = normalize_log_scores(sums)
    entropy = -np.sum(weights*log_weights, axis=-1)
    require_finite_arrays(entropy)
    return weights, entropy, logs, sums


def mix_forecasts(predictions, weights):
    """Identical per-origin weights across horizons and native channels."""
    result = {name: forecasts for name, forecasts in zip(CANDIDATES, predictions, strict=True)}
    result['weighted'], result['equal_weight'] = {}, {}
    for h in HORIZONS:
        stack = np.stack([p[h] for p in predictions], axis=-2)
        if weights.shape != stack.shape[:-1]:
            raise ValueError('Matched histories/origins/candidates required')
        result['weighted'][h] = np.sum(weights[..., None]*stack, axis=-2)
        result['equal_weight'][h] = stack.mean(axis=-2)
        require_finite_arrays(stack, result['weighted'][h], result['equal_weight'][h])
    return result


def predict(observations, candidates):
    """No evaluation-world label, hidden state or true parameters accepted."""
    if len(candidates) != 3:
        raise ValueError('Exactly three fixed candidates required')
    weights, entropy, logs, sums = rolling_weights(observations, candidates)
    forecasts, diagnostics = zip(*(c.forecast(observations) for c in candidates))
    return mix_forecasts(forecasts, weights), weights, entropy, logs, sums, dict(zip(CANDIDATES, diagnostics))


def practical_gate(reports, finite_all):
    criteria, ratios = {}, {}
    if not finite_all or any(not reports.get(w, {}).get('all_finite') for w in CANDIDATES):
        return {'available': False, 'passed': False, 'reason': 'finite valid predictions required everywhere'}
    for w in CANDIDATES:
        scores = reports[w]['conditional_spread_rmse_bp']
        a, e, weighted = (scores[m]['12'] for m in ('A', 'equal_weight', 'weighted'))
        if not np.isfinite([a, e, weighted]).all() or a <= 0 or e <= 0 or weighted < 0:
            return {'available': False, 'passed': False, 'reason': 'invalid RMSE contrast'}
        ratios[w] = {'weighted_over_A': weighted/a, 'weighted_over_equal': weighted/e}
        criteria[f'{w}_weighted_at_most_{"1_05_A" if w == "A" else "0_95_A"}'] = bool(weighted <= (1.05 if w == 'A' else .95)*a)
        if w != 'A':
            criteria[f'{w}_weighted_at_most_0_95_equal'] = bool(weighted <= .95*e)
    return {'available': True, 'passed': all(criteria.values()), 'criteria': criteria, 'h12_ratios': ratios}


def history_bootstrap(errors):
    """Only root151: independent B then C draws, paired methods within each world."""
    rng = np.random.Generator(np.random.PCG64(151))
    values, points = [], []
    for world in ('B', 'C'):
        a, b = (np.asarray(errors[world][m]) for m in ('weighted', 'equal_weight'))
        if a.shape != (75, 73) or b.shape != (75, 73):
            raise ValueError('Expected 75 histories x 73 origins per world/method')
        require_finite_arrays(a, b)
        scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
        if not scale:
            raise ValueError('Undefined zero reference error')
        a, b = ((x/scale)**2 for x in (a, b))
        a, b = a.sum(axis=1), b.sum(axis=1)
        if np.any(b <= 0):
            raise ValueError('Undefined reference error in possible draw')
        indices = rng.integers(0, 75, (2000, 75))
        values.append(1-np.sqrt(a[indices].sum(axis=1)/b[indices].sum(axis=1)))
        points.append(float(1-np.sqrt(a.sum()/b.sum())))
    interval = np.quantile(np.mean(values, axis=0), [.025, .975], method='linear')
    return {'available': True, 'equal_world_mean_relative_reduction': float(np.mean(points)),
            'world_relative_reductions_B_C': points, 'percentile_95_interval': interval.tolist(),
            'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 151, 'draws': 2000, 'histories_per_world': 75, 'origins_retained': 73,
            'resampling': 'independent B then C whole-history index matrices; paired methods within each world',
            'quantile_method': 'linear', 'uncertainty': 'test-history variation conditional on fixed fits/candidate set/worlds'}

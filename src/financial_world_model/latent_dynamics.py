"""EXP-004 frozen RRR encoding and observation-only affine mean dynamics."""
from dataclasses import dataclass

import numpy as np

from .baselines import ORIGINS, causal_windows, fit_affine_ols


@dataclass(frozen=True)
class FrozenRRR:
    channel_mean: np.ndarray
    channel_scale: np.ndarray
    x_mean: np.ndarray
    encoder: np.ndarray
    embedding_sd: np.ndarray

    @classmethod
    def from_record(cls, record, train_observations):
        scaler, fit = record['channel_scaler'], record['rrr_fits']['rrr_four_week']
        model = cls(*(np.asarray(a, dtype=np.float64) for a in (
            scaler['mean'], scaler['scale'], fit['x_mean'], fit['encoder'], fit['embedding_train_sd'])))
        if [a.shape for a in (model.channel_mean, model.channel_scale, model.x_mean,
                              model.encoder, model.embedding_sd)] != [(3,), (3,), (12,), (12, 2), (2,)]:
            raise ValueError('Frozen RRR dimensions disagree')
        if not all(np.isfinite(a).all() for a in vars(model).values()):
            raise ValueError('Nonfinite frozen encoder')
        if np.any(model.channel_scale <= 0) or np.any(model.embedding_sd <= 0):
            raise ValueError('Invalid frozen scales')
        mean = train_observations.mean(axis=(0, 1))
        sd = train_observations.std(axis=(0, 1))
        if not (np.array_equal(mean, model.channel_mean)
                and np.array_equal(np.where(sd == 0, 1., sd), model.channel_scale)):
            raise ValueError('Frozen scaler differs from training observations')
        x = ((causal_windows(train_observations) - mean) / model.channel_scale).reshape(-1, 12)
        np.testing.assert_allclose(x.mean(axis=0), model.x_mean, rtol=0, atol=1e-14)
        np.testing.assert_allclose(((x-model.x_mean) @ model.encoder).std(axis=0), model.embedding_sd,
                                   rtol=1e-13, atol=1e-14)
        return model

    def encode(self, observations, origins=ORIGINS):
        """Each window ends at its origin; future windows are evaluation targets only."""
        origins = np.asarray(origins)
        if origins.ndim != 1 or np.any(origins < 3) or np.any(origins >= observations.shape[1]):
            raise ValueError('Window extends outside observations')
        windows = np.stack([observations[:, t-3:t+1] for t in origins], axis=1)
        x = ((windows-self.channel_mean)/self.channel_scale).reshape(*windows.shape[:2], 12)
        return ((x-self.x_mean) @ self.encoder)/self.embedding_sd


def adjacent_pairs(z):
    """Slice within histories BEFORE flattening: t=3..86 -> t=4..87."""
    return z[:, :-1].reshape(-1, 2), z[:, 1:].reshape(-1, 2)


def native_affine(fit):
    """Column convention target = matrix @ feature + intercept; undo OLS scaling."""
    rows = fit.coefficients[:-1] / fit.scale[:, None]
    return rows.T, fit.coefficients[-1] - fit.mean @ rows


@dataclass(frozen=True)
class LatentDynamics:
    F: np.ndarray
    b: np.ndarray
    G: np.ndarray
    d: np.ndarray

    @classmethod
    def fit(cls, z, observations):
        x, target = adjacent_pairs(z)
        F, b = native_affine(fit_affine_ols(x, target))
        readout = fit_affine_ols(z.reshape(-1, 2), observations[:, ORIGINS+1].reshape(-1, 3))
        G, d = native_affine(readout)
        return cls(F, b, G, d), readout

    def rollout(self, z, steps):
        if not isinstance(steps, int) or steps < 0:
            raise ValueError('Nonnegative integer steps required')
        z = np.array(z, dtype=np.float64, copy=True)
        for _ in range(steps):
            z = z @ self.F.T + self.b
        return z

    def forecast(self, z, horizon):
        return self.rollout(z, horizon-1) @ self.G.T + self.d


def spectrum(F):
    values = np.linalg.eigvals(F)
    positive = sorted(float(v.real) for v in values if v.imag == 0 and v.real > 0)
    return {'eigenvalues': [{'real': float(v.real), 'imaginary': float(v.imag), 'modulus': float(abs(v)),
                             'half_life_weeks': float(np.log(.5)/np.log(v.real))
                             if v.imag == 0 and 0 < v.real < 1 else None} for v in values],
            'spectral_radius': float(max(abs(values))), 'stable': bool(max(abs(values)) < 1),
            'sorted_positive_real_differences_from_0_50_0_95':
                [abs(a-b) for a, b in zip(positive, [.50, .95])] if len(positive) == 2 else None,
            'two_positive_real_eigenvalues': len(positive) == 2}


def residual_diagnostics(z, model):
    errors = z[:, 1:] - model.rollout(z[:, :-1], 1)
    correlations = []
    for j in range(2):
        # Only within-history lag pairs; center each side over those paired samples.
        a, b = errors[:, :-1, j].ravel(), errors[:, 1:, j].ravel()
        a, b = a-a.mean(), b-b.mean()
        denominator = np.sqrt((a@a)*(b@b))
        correlations.append(float(a@b/denominator) if denominator > 0 else None)
    return {'rmse_per_coordinate': np.sqrt(np.mean(errors**2, axis=(0, 1))).tolist(),
            'lag_one_autocorrelation_per_coordinate': correlations,
            'residuals_per_history': errors.shape[1], 'lag_pairs_per_history': errors.shape[1]-1,
            'autocorrelation_convention': 'pooled Pearson over within-history lag pairs'}


def paired_bootstrap(recursive_errors, direct_errors):
    if recursive_errors.shape != (75, 85) or direct_errors.shape != (75, 85):
        raise ValueError('Expected paired 75 histories x 85 origins')
    a, b = (np.sum(e**2, axis=1) for e in (recursive_errors, direct_errors))
    indices = np.random.Generator(np.random.PCG64(111)).integers(0, 75, (2000, 75))
    excess = np.sqrt(a[indices].sum(axis=1)/b[indices].sum(axis=1))-1
    interval = np.quantile(excess, [.025, .975], method='linear')
    return {'relative_excess': float(np.sqrt(a.sum()/b.sum())-1),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'seed_root': 111, 'replicates': 2000, 'history_count': 75, 'origins_retained': 85,
            'resampling': 'paired whole histories; recompute pooled RMSE', 'quantile_method': 'linear'}


def decision(spectral, ratios):
    return {'stable': spectral['stable'], 'conditional_4w_within_1_25': ratios['4'] <= 1.25,
            'conditional_12w_within_1_25': ratios['12'] <= 1.25,
            'primary_signal': bool(spectral['stable'] and ratios['4'] <= 1.25 and ratios['12'] <= 1.25)}

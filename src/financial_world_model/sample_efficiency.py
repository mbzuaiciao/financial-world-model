"""EXP-005 subset-only fitting and fixed retention/bootstrap decisions."""
from dataclasses import dataclass

import numpy as np

from .baselines import HORIZONS, ORIGINS, causal_windows, fit_affine_ols, fit_linear_forecasters
from .jepa import ChannelScaler, context_features, training_pairs
from .latent_dynamics import FrozenRRR, LatentDynamics, spectrum
from .reduced_rank import ReducedRank2

TRAIN_ROOTS = (112, 113, 114)
BUDGETS = (5, 20, 50, 350)


def nested_prefix(observations, count):
    if count not in BUDGETS or len(observations) < count:
        raise ValueError('Expected one prescribed prefix budget')
    return observations[:count]


@dataclass(frozen=True)
class BudgetModel:
    encoder: FrozenRRR
    rrr: ReducedRank2
    dynamics: LatentDynamics
    direct: dict
    raw: dict

    def predict(self, observations):
        z = self.encoder.encode(observations)
        x = causal_windows(observations).reshape(*z.shape[:2], 12)
        return {
            'recursive': {h: self.dynamics.forecast(z, h) for h in HORIZONS},
            'rrr_direct': {h: self.direct[h].predict(z) for h in HORIZONS},
            'linear_ols': {h: self.raw[h].predict(x) for h in HORIZONS},
        }


def require_finite_arrays(*arrays):
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite fit or prediction; retain failure without replacement')


def fit_budget(observations):
    """Receives ONLY this budget's observations; no full-data parameters or labels."""
    require_finite_arrays(observations)
    scaler = ChannelScaler.fit(observations)
    x, targets = training_pairs(observations, scaler)
    rrr = ReducedRank2.fit(x, targets)
    encoder = FrozenRRR(scaler.mean, scaler.scale, rrr.x_mean, rrr.encoder, rrr.embedding_scale)
    z = encoder.encode(observations)
    dynamics, one = LatentDynamics.fit(z, observations)
    direct = {1: one, **{h: fit_affine_ols(z.reshape(-1, 2), observations[:, ORIGINS+h].reshape(-1, 3))
                        for h in (4, 12)}}
    raw = fit_linear_forecasters(observations)
    require_finite_arrays(*vars(encoder).values(), *vars(rrr).values(), *vars(dynamics).values(),
                          *(a for fit in (*direct.values(), *raw.values()) for a in vars(fit).values()))
    return BudgetModel(encoder, rrr, dynamics, direct, raw)


def fit_probes(model, observations, evaluation_only_states):
    """Separate supervised diagnostics; never consumed by BudgetModel.predict."""
    labels = evaluation_only_states[:, ORIGINS].reshape(-1, 2)
    features = {'rrr': model.encoder.encode(observations).reshape(-1, 2),
                'raw': causal_windows(observations).reshape(-1, 12)}
    probes = {name: fit_affine_ols(x, labels) for name, x in features.items()}
    require_finite_arrays(*(a for fit in probes.values() for a in vars(fit).values()))
    return probes


def retention_gate(state, full_state, conditional, full_conditional, F):
    """Fixed N=20 gate, also used descriptively for the other budgets."""
    state, full_state, conditional, full_conditional = (
        np.asarray(x, dtype=np.float64) for x in (state, full_state, conditional, full_conditional))
    if (state.shape != (2,) or full_state.shape != (2,) or conditional.shape != (3,)
            or full_conditional.shape != (3,) or np.shape(F) != (2, 2)):
        raise ValueError('Expected two state errors, three horizons and a 2x2 transition')
    if (not all(np.isfinite(x).all() for x in (state, full_state, conditional, full_conditional, F))
            or np.any(full_state <= 0) or np.any(full_conditional <= 0)
            or np.any(state < 0) or np.any(conditional < 0)):
        return {'available': False, 'passed': False, 'reason': 'nonfinite/invalid errors or transition'}
    spectral = spectrum(F)
    state_ratios, conditional_ratios = state/full_state, conditional/full_conditional
    modes = spectral['eigenvalues']
    positive_stable = all(v['imaginary'] == 0 and 0 < v['real'] < 1 for v in modes)
    # Boundaries expressed as eigenvalue intervals avoid subtraction roundoff at .60/.98.
    positive = sorted(v['real'] for v in modes) if positive_stable else []
    timescales = positive_stable and .50-.10 <= positive[0] <= .50+.10 and .95-.03 <= positive[1] <= .95+.03
    criteria = {'stable': spectral['stable'], 'both_state_ratios_at_most_1_25': bool(np.all(state_ratios <= 1.25)),
                'all_conditional_ratios_at_most_1_25': bool(np.all(conditional_ratios <= 1.25)),
                'two_positive_stable_modes_within_tolerances': bool(timescales)}
    return {'available': True, 'passed': all(criteria.values()), 'criteria': criteria,
            'state_rmse_ratios_to_same_root_350': state_ratios.tolist(),
            'conditional_rmse_ratios_to_same_root_350_h1_h4_h12': conditional_ratios.tolist()}


def comparative_signal(reductions):
    reductions = np.asarray(reductions, dtype=np.float64)
    if reductions.shape != (3,) or not np.isfinite(reductions).all():
        return {'available': False, 'passed': None, 'reason': 'all three fixed roots required'}
    return {'available': True, 'passed': bool(np.median(reductions) >= .05),
            'median_relative_reduction': float(np.median(reductions)),
            'range': [float(reductions.min()), float(reductions.max())]}


def paired_training_root_bootstrap(recursive_errors, raw_errors):
    """Same test histories for ALL fixed roots/methods in each root-116 draw."""
    recursive_errors, raw_errors = np.asarray(recursive_errors), np.asarray(raw_errors)
    if recursive_errors.shape != (3, 75, 85) or raw_errors.shape != (3, 75, 85):
        raise ValueError('All three roots and paired 75 x 85 errors required')
    require_finite_arrays(recursive_errors, raw_errors)
    a, b = (np.sum(x**2, axis=2) for x in (recursive_errors, raw_errors))
    if np.any(b.sum(axis=1) <= 0):
        raise ValueError('Undefined reduction with zero raw RMSE')
    indices = np.random.Generator(np.random.PCG64(116)).integers(0, 75, (2000, 75))
    # Pool all 85 origins, THEN take median of root-specific relative reductions.
    reductions = 1-np.sqrt(a[:, indices].sum(axis=2)/b[:, indices].sum(axis=2))
    medians = np.median(reductions, axis=0)
    interval = np.quantile(medians, [.025, .975], method='linear')
    return {'available': True, 'median_relative_reduction': float(np.median(1-np.sqrt(a.sum(axis=1)/b.sum(axis=1)))),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'seed_root': 116, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'resampling': 'paired whole histories shared by all roots/methods; median paired reduction within draw',
            'quantile_method': 'linear', 'uncertainty': 'test-sample only, conditional on fixed training roots/simulator'}

"""EXP-017: one fixed ten-replicate experiment; NumPy/stdlib CPU only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np

G = np.arange(1, 1000, dtype=float) / 1000.0
FLOOR = 1e-6
UNITS = np.array([20.0, 400.0])
LAWS = ((80.0, 8.0), (80.0, 28.0), (180.0, 8.0), (180.0, 28.0))
HORIZONS = (1, 4, 12)
RESULT = Path(__file__).resolve().parents[1] / 'docs/exp-017-results.json'
COMMAND = 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_learned_gradient_flow.py'


def profile(x, y):
    """Training moments only. Columns are mean/20 and variance/400."""
    residual = y[None, :, :] - np.stack((G, G**2), axis=1)[:, None, :] * x[None, :, :]
    intercept = residual.mean(axis=1)
    intercept[:, 1] = np.maximum(FLOOR, intercept[:, 1])
    losses = np.sum((residual - intercept[:, None, :])**2, axis=1)
    return intercept, losses


def fit(x0, x1):
    """No simulator parameters, latent laws, particle pairs or test arrays enter."""
    x, y = x0 / UNITS, x1 / UNITS
    intercept, losses = profile(x, y)
    indices = {'independent': tuple(np.argmin(losses, axis=0)),
               'structured': (int(np.argmin(losses.sum(axis=1))),) * 2}
    fits = {}
    for name, (im, iv) in indices.items():
        am, av = float(G[im]), float(G[iv]**2)
        b, c = float(intercept[im, 0]), float(intercept[iv, 1])
        fits[name] = {'a_m': am, 'a_v': av, 'b': b, 'c': c,
                      'grid_indices_zero_based': [int(im), int(iv)],
                      'objective_sse': float(losses[im, 0]+losses[iv, 1]),
                      'boundary_hits': {'mean_slope': bool(im in (0, len(G)-1)),
                                        'variance_slope': bool(iv in (0, len(G)-1)), 'c_floor': bool(c == FLOOR)}}
        if name == 'structured':
            kappa = -np.log(am)
            fits[name]['physical_parameters'] = {
                'kappa_per_week': float(kappa), 'theta_bp': 20*b/(1-am),
                'eta_bp_per_sqrt_week': float(np.sqrt(2*kappa*400*c/(1-am**2)))}
    return fits


def moments(x):
    return [float(np.mean(x)), float(np.var(x, ddof=0))]


def training_snapshots(rng):
    # These constants belong exclusively to simulation/evaluation, never fit().
    a, q = np.exp(-0.5), 400*(-np.expm1(-1.0))
    source, target = [], []
    for _ in range(16):
        m, s = rng.uniform(110, 140), rng.uniform(12, 18)
        x = m + s*rng.standard_normal(128)
        y = 150 + a*(x-150) + np.sqrt(q)*rng.standard_normal(128)
        source.append(moments(x))
        target.append(moments(y))
    return np.array(source), np.array(target)


def testing_snapshots(rng):
    observed, underlying = [], []
    for m, s in LAWS:
        for _ in range(8):
            observed.append(moments(m+s*rng.standard_normal(128)))
            underlying.append([m, s*s])
    return np.array(observed), np.array(underlying)


def exact_future(initial, h):
    a = np.exp(-0.5*h)
    return np.column_stack((150+(initial[:, 0]-150)*a, 400+(initial[:, 1]-400)*a*a))


def forecast(model, initial):
    z = initial.copy() / UNITS
    output = {}
    for h in range(1, 13):
        z = z*np.array([model['a_m'], model['a_v']]) + np.array([model['b'], model['c']])
        if h in HORIZONS:
            output[h] = z.copy()*UNITS
    return output


def evaluate(predictions, underlying, check, prefix):
    output = {}
    for h, pred in predictions.items():
        check(f'{prefix}:h{h}:finite_positive', bool(np.all(np.isfinite(pred)) and np.all(pred[:, 1] > 0)))
        truth = exact_future(underlying, h)
        em, es = pred[:, 0]-truth[:, 0], np.sqrt(pred[:, 1])-np.sqrt(truth[:, 1])
        distances = np.hypot(em, es)

        def aggregate(sl):
            return {'count': int(distances[sl].size), 'mean_w2_bp': float(np.mean(distances[sl])),
                    'mean_abs_mean_error_bp': float(np.mean(np.abs(em[sl]))),
                    'mean_abs_sd_error_bp': float(np.mean(np.abs(es[sl]))),
                    'mean_error_rmse_bp': float(np.sqrt(np.mean(em[sl]**2))),
                    'sd_error_rmse_bp': float(np.sqrt(np.mean(es[sl]**2)))}

        output[str(h)] = {'overall': aggregate(slice(None)),
                          'by_initial_law': {f'{m:g},{s:g}': aggregate(slice(8*i, 8*i+8))
                                             for i, (m, s) in enumerate(LAWS)},
                          'w2_each_bp': distances.tolist()}
    return output


def deterministic_checks(check):
    close = lambda a, b: bool(np.allclose(a, b, rtol=1e-12, atol=1e-12))
    # Exact particle transition moments and repeated affine recursion agree.
    initial = np.array([[80., 64.], [180., 784.]])
    a = np.exp(-0.5)
    oracle = {'a_m': a, 'a_v': a*a, 'b': 150*(1-a)/20, 'c': 1-a*a}
    for h, value in forecast(oracle, initial).items():
        check(f'identity:h{h}:exact_moment_recursion', close(value, exact_future(initial, h)))
    z = np.array([-np.sqrt(3.), 0., np.sqrt(3.)])
    weights = np.array([1/6, 2/3, 1/6])
    innovation = np.sqrt(400*(1-a*a))*z
    check('identity:transition_conditional_variance', close(weights @ innovation**2, 400*(-np.expm1(-1.))))
    # Scalar-loop reference independently checks every grid objective/intercept.
    x = np.array([[1., .2], [2., .7], [4., 1.1]])
    y = np.array([[2., .01], [3., .02], [4.5, .03]])
    intercept, losses = profile(x, y)
    ref_i, ref_l = [], []
    for slope in G:
        b = sum(y[:, 0]-slope*x[:, 0])/3
        c = max(FLOOR, sum(y[:, 1]-slope*slope*x[:, 1])/3)
        ref_i.append([b, c])
        ref_l.append([sum((y[:, 0]-slope*x[:, 0]-b)**2), sum((y[:, 1]-slope*slope*x[:, 1]-c)**2)])
    check('toy:profile_intercepts', close(intercept, ref_i))
    check('toy:objective_all_grid_points', close(losses, ref_l))
    fitted = fit(x*UNITS, y*UNITS)
    indices = np.argmin(ref_l, axis=0)
    joint = int(np.argmin(np.sum(ref_l, axis=1)))
    check('toy:independent_minimizers', fitted['independent']['grid_indices_zero_based'] == indices.tolist())
    check('toy:structured_minimizer', fitted['structured']['grid_indices_zero_based'] == [joint, joint])
    check('toy:constraint_active', bool(np.any(intercept[:, 1] == FLOOR)))
    tied = fit(np.ones((1, 2))*UNITS, np.ones((1, 2))*UNITS)
    check('toy:ties_choose_first', all(f['grid_indices_zero_based'] == [0, 0] for f in tied.values()))


def exercise(record, save):
    def check(name, passed):
        record['checks'][name] = {'passed': bool(passed)}

    deterministic_checks(check)
    record['replicates'] = []
    split_keys = set()
    for i in range(10):
        train_key, test_key = [20261213, i, 0], [20261213, i, 1]
        split_keys.update((tuple(train_key), tuple(test_key)))
        train_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(train_key)))
        x0, x1 = training_snapshots(train_rng)
        fits = {str(n): fit(x0[:n], x1[:n]) for n in (4, 16)}
        frozen = json.dumps(fits, sort_keys=True)
        # Test RNG and arrays do not exist until all fitting is finished.
        test_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(test_key)))
        test, underlying = testing_snapshots(test_rng)
        check(f'rep{i}:counts', x0.shape == x1.shape == (16, 2) and test.shape == underlying.shape == (32, 2))
        check(f'rep{i}:split_separation', train_key != test_key and train_rng is not test_rng
              and not np.shares_memory(x0, test) and not np.shares_memory(x1, test))
        row = {'replicate': i, 'train_seed_sequence': train_key, 'test_seed_sequence': test_key,
               'train_initial_moments': x0.tolist(), 'train_next_moments': x1.tolist(),
               'test_initial_observed_moments': test.tolist(), 'budgets': {},
               'audit': 'both budgets fitted before test RNG/arrays were constructed; fit accepts only train snapshot arrays'}
        for budget, models in fits.items():
            row['budgets'][budget] = {name: {'fit': model, 'metrics': evaluate(forecast(model, test), underlying, check,
                                                       f'rep{i}:n{budget}:{name}')}
                                      for name, model in models.items()}
            check(f'rep{i}:n{budget}:subset_training_loss',
                  models['independent']['objective_sse'] <= models['structured']['objective_sse'] + 1e-12)
        a = float(np.exp(-0.5))
        controls = {'persistence': {'a_m': 1., 'a_v': 1., 'b': 0., 'c': 0.},
                    'oracle_evaluation_only': {'a_m': a, 'a_v': a*a, 'b': 150*(1-a)/20, 'c': 1-a*a}}
        row['controls'] = {name: evaluate(forecast(model, test), underlying, check, f'rep{i}:{name}')
                           for name, model in controls.items()}
        check(f'rep{i}:fits_frozen_after_evaluation', frozen == json.dumps(fits, sort_keys=True))
        baseline = row['budgets']['4']['independent']['metrics']['12']['overall']['mean_w2_bp']
        structured = row['budgets']['4']['structured']['metrics']['12']['overall']['mean_w2_bp']
        row['primary'] = {'baseline_w2_bp': baseline, 'structured_w2_bp': structured,
                          'relative_improvement': (baseline-structured)/baseline if baseline != 0 else None,
                          'strict_win': bool(structured < baseline)}
        record['replicates'].append(row)
        save()  # Preserve completed replicates, even if a later replicate fails.
    check('complete:ten_replicates', len(record['replicates']) == 10)
    check('complete:twenty_distinct_split_seed_recipes', len(split_keys) == 20)
    check('complete:5760_forecasts', sum(len(r['controls'])*3*32 + sum(len(b)*3*32 for b in r['budgets'].values())
                                       for r in record['replicates']) == 5760)
    primary = [r['primary'] for r in record['replicates']]
    defined = all(p['relative_improvement'] is not None for p in primary)
    median = float(np.median([p['relative_improvement'] for p in primary])) if defined else None
    wins = sum(p['strict_win'] for p in primary)
    passed = defined and median >= .10 and wins >= 7
    record['primary_gate'] = {'median_relative_improvement': median, 'strict_wins': wins,
                              'required_median': .10, 'required_wins': 7, 'passed': bool(passed),
                              'decision': 'GO (matched-law setup only)' if passed else 'NO-GO for this setup'}


def main():
    with RESULT.open('x', encoding='utf-8') as handle:
        record = {'experiment': 'EXP-017', 'issue': 48, 'status': 'started', 'command': COMMAND,
                  'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'versions': {'python': platform.python_version(), 'numpy': np.__version__},
                  'platform': platform.platform(), 'device': 'CPU',
                  'configuration': {'replicates': 10, 'root_entropy': 20261213, 'rng': 'Generator(PCG64(SeedSequence([root,i,split])))',
                                    'train_ensembles': 16, 'budgets_nested': [4, 16], 'particles_per_ensemble': 128,
                                    'train_m_uniform_bp': [110, 140], 'train_s_uniform_bp': [12, 18],
                                    'test_laws_mean_sd_bp': LAWS, 'test_ensembles_per_law': 8, 'horizons_weeks': HORIZONS,
                                    'units_mean_variance': UNITS.tolist(), 'grid': 'arange(1,1000)/1000; variance slopes grid squared',
                                    'c_floor': FLOOR, 'variance_ddof': 0,
                                    'draw_order': 'per train ensemble: uniform m, uniform s, 128 initial normals, 128 innovations; per test law then ensemble: 128 initial normals',
                                    'simulator_evaluation_only': {'kappa_per_week': .5, 'theta_bp': 150., 'eta_bp_per_sqrt_week': 20.}},
                  'checks': {}}

        def save():
            handle.seek(0)
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.truncate()
            handle.flush()

        save()
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                exercise(record, save)
            record['status'] = 'completed' if all(c['passed'] for c in record['checks'].values()) else 'failed_validation'
        except Exception:
            record['status'] = 'execution_failed'
            record['exception'] = traceback.format_exc()
        record['failed_checks'] = [k for k, c in record['checks'].items() if not c['passed']]
        save()
    print(json.dumps({k: record[k] for k in ('status', 'primary_gate', 'failed_checks', 'exception') if k in record}, indent=2))
    return 0 if record['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())

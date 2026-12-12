"""EXP-018: one fixed common-noise robustness exercise; NumPy/stdlib CPU."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np

import run_learned_gradient_flow as frozen
from run_learned_gradient_flow import fit, forecast, moments, testing_snapshots

ROOT = 20261214
WORLDS = {'matched': 0.5, 'misspecified': 0.15}  # kappa_v; simulator/evaluation only.
THETA, V, KAPPA_M = 150.0, 400.0, 0.5
RESULT = Path(__file__).resolve().parents[1] / 'docs/exp-018-results.json'
COMMAND = 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_misspecified_gradient_flow.py'


def exact_future(initial, h, kappa_v):
    return np.column_stack((THETA+(initial[:, 0]-THETA)*np.exp(-KAPPA_M*h),
                            V+(initial[:, 1]-V)*np.exp(-2*kappa_v*h)))


def transition(x0, m0, z1, kappa_v):
    m1 = THETA+(m0-THETA)*np.exp(-KAPPA_M)
    return m1+np.exp(-kappa_v)*(x0-m0)+np.sqrt(V*(-np.expm1(-2*kappa_v)))*z1


def paired_training(rng):
    source, targets = [], {world: [] for world in WORLDS}
    digest = hashlib.sha256()
    for _ in range(16):
        m0, s0 = rng.uniform(110, 140), rng.uniform(12, 18)
        z0, z1 = rng.standard_normal(128), rng.standard_normal(128)
        digest.update(np.array([m0, s0]).tobytes())
        digest.update(z0.tobytes())
        digest.update(z1.tobytes())
        x0 = m0+s0*z0
        source.append(moments(x0))
        # Both transitions consume the very same source and innovations.
        for world, kv in WORLDS.items():
            targets[world].append(moments(transition(x0, m0, z1, kv)))
    return np.array(source), {world: np.array(y) for world, y in targets.items()}, digest.hexdigest()


def oracle(kappa_v):
    am, av = float(np.exp(-KAPPA_M)), float(np.exp(-2*kappa_v))
    return {'a_m': am, 'a_v': av, 'b': THETA*(1-am)/20, 'c': V*(1-av)/400}


def evaluate(predictions, underlying, kv, check, prefix):
    output = {}
    for h, pred in predictions.items():
        check(f'{prefix}:h{h}:finite_positive', bool(np.all(np.isfinite(pred)) and np.all(pred[:, 1] > 0)))
        truth = exact_future(underlying, h, kv)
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
                                             for i, (m, s) in enumerate(frozen.LAWS)},
                          'w2_each_bp': distances.tolist()}
    return output


def paired_outcome(worlds):
    out = {}
    for world in WORLDS:
        primary = worlds[world]['budgets']['16']
        baseline = primary['independent']['metrics']['12']['overall']['mean_w2_bp']
        structured = primary['structured']['metrics']['12']['overall']['mean_w2_bp']
        out[world] = {'baseline_w2_bp': baseline, 'structured_w2_bp': structured,
                      'relative_improvement': (baseline-structured)/baseline if baseline != 0 else None,
                      'strict_structured_win': bool(structured < baseline)}
    rm, rx = (out[w]['relative_improvement'] for w in WORLDS)
    out['D'] = rm-rx if rm is not None and rx is not None else None
    return out


def gate(outcomes):
    defined = all(p['D'] is not None for p in outcomes)
    median = float(np.median([p['D'] for p in outcomes])) if defined else None
    count = sum(p['D'] is not None and p['D'] > 0 for p in outcomes)
    passed = defined and median >= .10 and count >= 7
    return {'median_D': median, 'strict_positive_D_count': count, 'required_median_D': .10,
            'required_positive_count': 7, 'all_relative_values_defined': defined, 'passed': bool(passed),
            'decision': 'GO for this sensitivity setup only' if passed else 'NO-GO for predeclared sensitivity hypothesis'}


def deterministic_checks(check):
    # Frozen toy checks have no random draws and never invoke EXP-017.main().
    frozen.deterministic_checks(lambda name, value: check('frozen:'+name, value))
    check('reuse:fit_identity', fit is frozen.fit)
    check('reuse:forecast_identity', forecast is frozen.forecast)
    close = lambda a, b: bool(np.allclose(a, b, rtol=1e-12, atol=1e-12))
    initial = np.array([[80., 64.], [180., 784.]])
    z = np.array([-np.sqrt(3.), 0., np.sqrt(3.)])
    weights = np.array([1/6, 2/3, 1/6])
    for world, kv in WORLDS.items():
        # Tensor-product quadrature integrates independent Z0,Z1 quadratic moments.
        m0, s0 = 123., 14.
        x0 = (m0+s0*z)[:, None]
        x1 = transition(x0, m0, z[None, :], kv)
        joint = weights[:, None]*weights[None, :]
        mean = float(np.sum(joint*x1))
        variance = float(np.sum(joint*(x1-mean)**2))
        expected = exact_future(np.array([[m0, s0*s0]]), 1, kv)[0]
        check(world+':analytic_transition_moments', close([mean, variance], expected))
        for h, pred in forecast(oracle(kv), initial).items():
            check(f'{world}:h{h}:oracle_recursion', close(pred, exact_future(initial, h, kv)))
        if world == 'matched':
            old = 150+np.exp(-.5)*(x0-150)+np.sqrt(400*(-np.expm1(-1.)))*z[None, :]
            check('matched:OU_particle_transition_identity', close(x1, old))
            check('matched:OU_marginal_identity', close(exact_future(initial, 4, kv), frozen.exact_future(initial, 4)))
    check('misspecified:intentional_slope_mismatch', not close(np.exp(-2*WORLDS['misspecified']), np.exp(-KAPPA_M)**2))
    check('matched:shared_slope_identity', close(np.exp(-2*WORLDS['matched']), np.exp(-KAPPA_M)**2))
    # Boundary arithmetic, including undefined denominators, is fixed before data.
    fixture = lambda d: {'D': d}
    check('gate:inclusive_threshold', gate([fixture(.10)]*7+[fixture(.20)]*3)['passed'])
    check('gate:strict_count', not gate([fixture(.20)]*6+[fixture(0.)]*4)['passed'])
    check('gate:undefined_fails', not gate([fixture(None)]+[fixture(.20)]*9)['passed'])


def exercise(record, save):
    def check(name, value):
        record['checks'][name] = {'passed': bool(value)}
    deterministic_checks(check)
    record['replicates'] = []
    seed_keys = set()
    events = []
    # Fit every world/budget/replicate before generating any test observation.
    for i in range(10):
        key = [ROOT, i, 0]
        seed_keys.add(tuple(key))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        x0, targets, common_hash = paired_training(rng)
        check(f'rep{i}:training_counts', x0.shape == (16, 2) and all(y.shape == (16, 2) for y in targets.values()))
        models = {world: {str(n): fit(x0[:n], y[:n]) for n in (4, 16)} for world, y in targets.items()}
        events.append(f'fit_all_worlds_budgets_rep{i}')
        row = {'replicate': i, 'train_seed_sequence': key, 'test_seed_sequence': [ROOT, i, 1],
               'common_training_draws_sha256': common_hash, 'train_initial_moments': x0.tolist(),
               'train_next_moments_by_world': {w: y.tolist() for w, y in targets.items()},
               'fit_identity_before_test': hashlib.sha256(json.dumps(models, sort_keys=True).encode()).hexdigest(),
               'worlds': {w: {'budgets': {n: {name: {'fit': model} for name, model in methods.items()}
                                        for n, methods in budgets.items()}} for w, budgets in models.items()}}
        record['replicates'].append(row)
        save()
    record['fit_before_test_events'] = events.copy()
    for row in record['replicates']:
        i = row['replicate']
        key = row['test_seed_sequence']
        seed_keys.add(tuple(key))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        test, underlying = testing_snapshots(rng)
        events.append(f'test_rep{i}')
        check(f'rep{i}:test_counts', test.shape == underlying.shape == (32, 2))
        check(f'rep{i}:split_keys_distinct', key != row['train_seed_sequence'])
        row['test_initial_observed_moments'] = test.tolist()
        for world, kv in WORLDS.items():
            wr = row['worlds'][world]
            for n, methods in wr['budgets'].items():
                for name, entry in methods.items():
                    entry['metrics'] = evaluate(forecast(entry['fit'], test), underlying, kv, check, f'rep{i}:{world}:n{n}:{name}')
                check(f'rep{i}:{world}:n{n}:subset_training_loss',
                      methods['independent']['fit']['objective_sse'] <= methods['structured']['fit']['objective_sse']+1e-12)
            controls = {'persistence': {'a_m': 1., 'a_v': 1., 'b': 0., 'c': 0.},
                        'oracle_evaluation_only': oracle(kv)}
            wr['controls'] = {name: evaluate(forecast(model, test), underlying, kv, check, f'rep{i}:{world}:{name}')
                              for name, model in controls.items()}
        models_after = {w: {n: {name: entry['fit'] for name, entry in methods.items()}
                            for n, methods in wr['budgets'].items()} for w, wr in row['worlds'].items()}
        after = hashlib.sha256(json.dumps(models_after, sort_keys=True).encode()).hexdigest()
        check(f'rep{i}:fits_frozen_after_evaluation', after == row['fit_identity_before_test'])
        row['primary'] = paired_outcome(row['worlds'])
        save()
    record['execution_events'] = events
    counts = {'paired_training_ensembles': sum(len(r['train_initial_moments']) for r in record['replicates']),
              'paired_test_initial_ensembles': sum(len(r['test_initial_observed_moments']) for r in record['replicates']),
              'fitted_models': sum(len(methods) for r in record['replicates'] for w in r['worlds'].values() for methods in w['budgets'].values()),
              'forecasts': sum(len(v['w2_each_bp']) for r in record['replicates'] for w in r['worlds'].values()
                               for methods in [*w['budgets'].values(), w['controls']] for entry in methods.values()
                               for v in (entry['metrics'] if 'metrics' in entry else entry).values())}
    record['counts'] = counts
    check('complete:counts', counts == {'paired_training_ensembles': 160, 'paired_test_initial_ensembles': 320,
                                        'fitted_models': 80, 'forecasts': 11520})
    check('complete:replicates', len(record['replicates']) == 10)
    check('complete:twenty_unique_new_seed_keys', len(seed_keys) == 20 and all(k[0] == 20261214 for k in seed_keys))
    check('complete:all_fitting_before_any_test', len(events) == 20 and all(e.startswith('fit_') for e in events[:10])
          and all(e.startswith('test_') for e in events[10:]))
    outcomes = [r['primary'] for r in record['replicates']]
    record['primary_gate'] = gate(outcomes)
    mismatch = [p['misspecified'] for p in outcomes]
    defined = all(p['relative_improvement'] is not None for p in mismatch)
    record['misspecified_harm_descriptive'] = {
        'median_relative_improvement': float(np.median([p['relative_improvement'] for p in mismatch])) if defined else None,
        'strict_structured_wins': sum(p['strict_structured_win'] for p in mismatch),
        'mean_baseline_w2_bp': float(np.mean([p['baseline_w2_bp'] for p in mismatch])),
        'mean_structured_w2_bp': float(np.mean([p['structured_w2_bp'] for p in mismatch]))}


def main():
    with RESULT.open('x', encoding='utf-8') as handle:
        record = {'experiment': 'EXP-018', 'issue': 50, 'status': 'started', 'command': COMMAND,
                  'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'imported_exp017_script_sha256': hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest(),
                  'reused_functions': ['fit', 'forecast', 'moments', 'testing_snapshots', 'deterministic_checks'],
                  'versions': {'python': platform.python_version(), 'numpy': np.__version__},
                  'platform': platform.platform(), 'device': 'CPU',
                  'configuration': {'root_entropy': ROOT, 'replicates': 10,
                                    'rng': 'Generator(PCG64(SeedSequence([20261214,i,split])))',
                                    'train_ensembles_paired': 16, 'budgets_nested': [4, 16], 'particles_per_ensemble': 128,
                                    'train_m_uniform_bp': [110, 140], 'train_s_uniform_bp': [12, 18],
                                    'test_laws_mean_sd_bp': frozen.LAWS, 'test_ensembles_per_law': 8,
                                    'horizons_weeks': frozen.HORIZONS, 'variance_ddof': 0,
                                    'units_mean_variance': frozen.UNITS.tolist(), 'grid': 'G=arange(1,1000)/1000; G squared for variance',
                                    'c_floor': frozen.FLOOR, 'primary_budget': 16, 'primary_horizon': 12,
                                    'draw_order': 'per ensemble: uniform m0, uniform s0, 128 initial normals, 128 innovations; both worlds share draws; test law then ensemble, 128 initial normals',
                                    'worlds_simulator_evaluation_only': {w: {'theta_bp': THETA, 'equilibrium_variance_bp2': V,
                                                                          'kappa_mean_per_week': KAPPA_M, 'kappa_centered_per_week': kv,
                                                                          'innovation_variance_bp2': float(V*(-np.expm1(-2*kv))),
                                                                          'diffusion_bp_per_sqrt_week': float(np.sqrt(2*kv*V))}
                                                                       for w, kv in WORLDS.items()}}, 'checks': {}}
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
    print(json.dumps({k: record[k] for k in ('status', 'primary_gate', 'misspecified_harm_descriptive', 'failed_checks', 'exception') if k in record}, indent=2))
    return 0 if record['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())

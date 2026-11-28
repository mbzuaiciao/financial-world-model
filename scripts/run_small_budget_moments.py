"""EXP-011: three fixed twenty-history fits; one shared fresh-test evaluation."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS
from financial_world_model.gaussian_moments import decisions, residual_diagnostics
from financial_world_model.sample_efficiency import fit_budget
from financial_world_model.threshold_world import QuadraticTransition, generate_histories
from run_gaussian_moments import (
    evaluate, freeze_arrays, mean_parameters, parameter_hash, predict, report_decisions,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-011-results.json'
TRAIN_ROOTS = (131, 132, 133)
METHODS = ('gaussian_closure', 'quadratic_point', 'recursive', 'rrr_direct', 'linear_ols')


def failed_decisions():
    return decisions([None]*3, [None]*3, [None]*3, False)


def summary(values):
    """Never omit a failed root from a descriptive median/range."""
    if len(values) != 3 or any(v is None or not np.isfinite(v) for v in values):
        return {'available': False, 'reason': 'all three fixed roots required'}
    return {'available': True, 'median': float(np.median(values)),
            'range': [float(min(values)), float(max(values))]}


def aggregate(configurations, split):
    gates = {}
    for name in ('practical', 'mechanistic'):
        count = sum(c.get('decisions' if split == 'test' else 'validation_decisions',
                          failed_decisions())[name]['passed'] for c in configurations)
        gates[name] = {'passed': count >= 2, 'passing_roots': count, 'required_roots': 2, 'total_roots': 3}
    conditional, ratios = {}, {}
    for method in METHODS:
        conditional[method], ratios[method] = {}, {}
        for h in HORIZONS:
            values, paired = [], []
            for c in configurations:
                metrics = c.get(split, {}).get('conditional_spread_rmse_bp', {})
                value = metrics.get(method, {}).get(str(h))
                numerator = metrics.get('gaussian_closure', {}).get(str(h))
                values.append(value)
                paired.append(numerator/value if numerator is not None and value is not None and value > 0 else None)
            conditional[method][str(h)] = summary(values)
            ratios[method][str(h)] = summary(paired)
    return {'decisions': gates, 'conditional_spread_rmse_bp': conditional,
            'closure_to_reference_ratios': ratios}


def practical_bootstrap(closure_errors, affine_errors):
    """One root135 draw matrix, shared by all three roots and both methods."""
    a, b = np.asarray(closure_errors, dtype=float), np.asarray(affine_errors, dtype=float)
    if a.shape != (3, 75, 85) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('All three finite paired 75 x 85 errors required')
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if scale == 0:
        raise ValueError('Undefined zero reference error')
    a, b = (np.sum((e/scale)**2, axis=2) for e in (a, b))
    if np.any(b <= 0):
        raise ValueError('Undefined reference error in possible draw')
    indices = np.random.Generator(np.random.PCG64(135)).integers(0, 75, (2000, 75))
    reductions = 1-np.sqrt(a[:, indices].sum(axis=2)/b[:, indices].sum(axis=2))
    medians = np.median(reductions, axis=0)
    interval = np.quantile(medians, [.025, .975], method='linear')
    return {'available': True, 'median_relative_reduction': float(np.median(1-np.sqrt(a.sum(axis=1)/b.sum(axis=1)))),
            'percentile_95_interval': interval.tolist(), 'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'root': 135, 'draws': 2000, 'histories': 75, 'origins_retained': 85,
            'contrast': 'h12 conditional closure versus same-budget affine',
            'resampling': 'paired whole histories shared by all roots/methods; pooled RMSE per root then median reduction within draw',
            'quantile_method': 'linear', 'uncertainty': 'test-history variation conditional on three fixed training samples and simulator'}


def fit_configuration(observations, record, save):
    """Only this sample's observations enter any fit; freeze before covariance."""
    clock = perf_counter()
    model = fit_budget(observations)
    z = model.encoder.encode(observations)
    quadratic = QuadraticTransition.fit(z)
    record['mean_fit_seconds'] = perf_counter()-clock
    record['parameters'] = mean_parameters(model, quadratic)
    record['frozen_mean_parameter_sha256'] = parameter_hash(record['parameters'])
    freeze_arrays(model, quadratic)
    record['mean_arrays_read_only_before_covariance'] = True
    save()
    clock = perf_counter()
    V, record['training_residual_diagnostics'] = residual_diagnostics(z, quadratic)
    record['covariance_estimation_seconds'] = perf_counter()-clock
    V.setflags(write=False)
    record['innovation_covariance'] = V.tolist()
    assert parameter_hash(mean_parameters(model, quadratic)) == record['frozen_mean_parameter_sha256']
    record['mean_parameters_unchanged_after_covariance'] = True
    save()
    clock = perf_counter()
    _, record['training_prediction_diagnostics'] = predict(observations, model, quadratic, V)
    record['training_prediction_seconds'] = perf_counter()-clock
    return model, quadratic, V


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-011 including partial/failed runs; root134 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-011 implementation/protocol before scientific execution.')
    started = perf_counter()
    paths = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    result = {'experiment': 'EXP-011', 'status': 'started; no replacement run',
        'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': version('torch'),
                        'pytest': version('pytest'), 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
        'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_small_budget_moments.py',
        'protocol': {'training_roots': list(TRAIN_ROOTS), 'histories_per_training_root': 20,
            'validation': [126, 75], 'test': [134, 75], 'retained_observations': 100, 'burn_in_transitions': 400,
            'origins_inclusive': [3, 87], 'transition_origins_inclusive': [3, 86], 'horizons': [1, 4, 12],
            'initial_encoded_covariance': 'zero', 'innovation_law': 'zero-mean iid Gaussian; centered training population covariance; no residual-mean correction',
            'practical_h12_reduction': .05, 'mechanistic_h12_reduction': .25, 'h4_tolerance': 1.05, 'required_passing_roots': 2,
            'bootstrap_root': 135, 'bootstrap_draws': 2000,
            'psd_tolerance': '100*float64_eps*dimension*max(1,spectral_norm); symmetrize only; no projection/floor'},
        'configurations': [], 'test_root_status': '134 not generated',
        'limitations': ['three fixed training samples; no training-population or parameter uncertainty',
            'independent stationary histories differ from market calendar-time scarcity',
            'Gaussian closure discards higher moments; Markov/iid/homoskedastic residual assumptions unvalidated',
            'fixed rank-two representation and readout; finite burn-in and sampled rollouts; no global stability claim',
            'one synthetic mechanism; no causal/economic identification, joint calibration or real-market validity',
            'EXP-010 is descriptive context on different train/test roots, not paired retention evidence',
            'single-run timings excluding imports; no controlled benchmark or peak-memory measurement']}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    def fail(record, stage, error):
        record.setdefault('failures', []).append({'stage': stage, 'error': repr(error), 'replacement': False})
        record['decisions'] = failed_decisions()
        save()
    contexts, all_errors = {}, {}
    try:
        validation = generate_histories(75, 100, seed=126)
        for seed in TRAIN_ROOTS:
            record = {'training_root': seed, 'training_histories': 20, 'failures': []}
            result['configurations'].append(record)
            save()
            clock = perf_counter()
            try:
                training = generate_histories(20, 100, seed=seed)
                record['training_simulation_seconds'] = perf_counter()-clock
                contexts[seed] = fit_configuration(training.observations, record, save)
            except Exception as error:
                record['failed_fit_elapsed_seconds'] = perf_counter()-clock
                fail(record, 'fit/covariance/training prediction', error)
                continue
            clock = perf_counter()
            try:
                record['validation'], _ = evaluate(validation, *contexts[seed])
                finite = record['training_prediction_diagnostics']['all_forecasts_finite'] and record['validation']['prediction_diagnostics']['all_forecasts_finite']
                record['validation_decisions'] = report_decisions(record['validation'], finite)
            except Exception as error:
                fail(record, 'validation', error)
            record['validation_seconds'] = perf_counter()-clock
            save()
        result['validation_summary'] = aggregate(result['configurations'], 'validation')
        result['validation_persisted_before_test'] = True
        save()
        print(json.dumps({'validation': result['validation_summary']['decisions']}), flush=True)
        result['test_root_status'] = '134 inspected; one common generation/evaluation; later reuse is benchmark only'
        save()
        clock = perf_counter()
        test = generate_histories(75, 100, seed=134)
        result['test_simulation_seconds'] = perf_counter()-clock
        for record in result['configurations']:
            seed = record['training_root']
            if seed not in contexts:
                record['decisions'] = failed_decisions()
                continue
            clock = perf_counter()
            try:
                record['test'], errors = evaluate(test, *contexts[seed])
                all_finite = not record['failures'] and all(d['all_forecasts_finite'] for d in (
                    record['training_prediction_diagnostics'], record['validation']['prediction_diagnostics'], record['test']['prediction_diagnostics']))
                record['decisions'] = report_decisions(record['test'], all_finite)
                if all_finite:
                    all_errors[seed] = errors
            except Exception as error:
                fail(record, 'test', error)
            record['test_seconds'] = perf_counter()-clock
            try:
                assert parameter_hash(mean_parameters(*contexts[seed][:2])) == record['frozen_mean_parameter_sha256']
                record['mean_parameters_unchanged_after_evaluation'] = True
            except Exception as error:
                all_errors.pop(seed, None)
                fail(record, 'frozen parameter verification', error)
            save()
        result['test_summary'] = aggregate(result['configurations'], 'test')
        clock = perf_counter()
        if len(all_errors) == 3:
            try:
                result['h12_practical_bootstrap'] = practical_bootstrap(
                    [all_errors[s]['gaussian_closure'][12] for s in TRAIN_ROOTS],
                    [all_errors[s]['recursive'][12] for s in TRAIN_ROOTS])
            except ValueError as error:
                result['h12_practical_bootstrap'] = {'available': False, 'reason': repr(error)}
        else:
            result['h12_practical_bootstrap'] = {'available': False, 'reason': 'all three valid fits/contrasts required; no omitted roots'}
        result['bootstrap_seconds'] = perf_counter()-clock
        result['status'] = 'complete; all outcomes including failures retained; no tuning or rerun'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'test': result['test_summary']['decisions'], 'bootstrap': result['h12_practical_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
                      elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

"""EXP-005 fixed 3 roots x 4 nested budgets; one common fresh-test evaluation."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS, ORIGINS, causal_windows, kalman_filter, kalman_forecast
from financial_world_model.latent_dynamics import decision, native_affine, residual_diagnostics, spectrum
from financial_world_model.sample_efficiency import (
    BUDGETS, TRAIN_ROOTS, comparative_signal, fit_budget, fit_probes, nested_prefix,
    paired_training_root_bootstrap, require_finite_arrays, retention_gate,
)
from financial_world_model.simulator import A, C, H, generate_histories
from run_baselines import CHANNELS, STATES, discrimination, error_metrics, state_metrics

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-005-results.json'


def affine_record(fit):
    matrix, intercept = native_affine(fit)
    return {'matrix': matrix.tolist(), 'intercept': intercept.tolist()}


def fitted_record(model, probes):
    return {'encoder': {k: v.tolist() for k, v in vars(model.encoder).items()},
            'rrr': {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(model.rrr).items()},
            'dynamics': {k: v.tolist() for k, v in vars(model.dynamics).items()},
            'direct_readouts': {str(h): affine_record(f) for h, f in model.direct.items()},
            'raw_readouts': {str(h): affine_record(f) for h, f in model.raw.items()},
            'evaluation_only_state_probes': {k: affine_record(f) for k, f in probes.items()}}


def score_predictions(histories, predictions):
    """Predictions already exist; simulator truth/parameters used only for evaluation."""
    y, truth = histories.observations, histories.evaluation_only_states[:, ORIGINS]
    regimes = {'fundamental_dominant': truth[..., 0]-truth[..., 1] >= .5,
               'liquidity_dominant': truth[..., 1]-truth[..., 0] >= .5}
    report = {'forecast': {}, 'conditional_spread_response_rmse_bp': {}}
    conditional_errors = {}
    for name, forecasts in predictions.items():
        report['forecast'][name], report['conditional_spread_response_rmse_bp'][name] = {}, {}
        conditional_errors[name] = {}
        for h, prediction in forecasts.items():
            require_finite_arrays(prediction)
            error = prediction-y[:, ORIGINS+h]
            report['forecast'][name][str(h)] = {
                'channels': {c: error_metrics(error[..., i]) for i, c in enumerate(CHANNELS)},
                'spread_by_regime': {r: {'count': int(mask.sum()), **error_metrics(error[..., 0][mask])}
                                     for r, mask in regimes.items()}}
            target = C[0]+truth @ (H[0] @ np.linalg.matrix_power(A, h))
            conditional_errors[name][h] = prediction[..., 0]-target
            report['conditional_spread_response_rmse_bp'][name][str(h)] = error_metrics(conditional_errors[name][h])['rmse']
    # Nonfinite scores fail the associated configuration rather than writing NaN.
    json.dumps(report, allow_nan=False)
    return report, conditional_errors


def fixed_references(histories):
    y = histories.observations
    windows = causal_windows(y)
    filtered, covariance = kalman_filter(windows)
    predictions = {'persistence': {h: windows[:, :, -1] for h in HORIZONS},
                   'kalman_known': {h: kalman_forecast(filtered, h) for h in HORIZONS}}
    report, _ = score_predictions(histories, predictions)
    truth = histories.evaluation_only_states[:, ORIGINS]
    report.update(state_inference={'kalman_known': state_metrics(filtered, truth)},
                  mechanism_discrimination={'kalman_known': discrimination(filtered, truth)},
                  kalman_shared_posterior_covariance=covariance.tolist())
    return report


def evaluate(histories, model, probes, references):
    predictions = model.predict(histories.observations)
    np.testing.assert_allclose(predictions['recursive'][1], predictions['rrr_direct'][1], atol=1e-12, rtol=1e-13)
    report, errors = score_predictions(histories, predictions)
    y, truth = histories.observations, histories.evaluation_only_states[:, ORIGINS]
    z = model.encoder.encode(y)
    features = {'rrr': z, 'raw': causal_windows(y).reshape(*z.shape[:2], 12)}
    estimates = {name: probes[name].predict(x) for name, x in features.items()}
    require_finite_arrays(*estimates.values())
    report['state_inference'] = {name: state_metrics(estimate, truth) for name, estimate in estimates.items()}
    report['mechanism_discrimination'] = {name: discrimination(estimate, truth) for name, estimate in estimates.items()}
    report['h1_equals_direct'] = True
    report['latent_residuals'] = residual_diagnostics(z, model.dynamics)
    conditional = report['conditional_spread_response_rmse_bp']
    report['conditional_recursive_to_direct_ratios'] = {str(h): conditional['recursive'][str(h)]/conditional['rrr_direct'][str(h)] for h in HORIZONS}
    report['exp004_feasibility'] = decision(spectrum(model.dynamics.F), report['conditional_recursive_to_direct_ratios'])
    report['ratios_to_known_kalman'] = {
        'state_rmse': {name: {s: report['state_inference'][name][s]['rmse_state_units']/references['state_inference']['kalman_known'][s]['rmse_state_units'] for s in STATES} for name in ('rrr', 'raw')},
        'conditional_rmse': {name: {str(h): values[str(h)]/references['conditional_spread_response_rmse_bp']['kalman_known'][str(h)] for h in HORIZONS} for name, values in conditional.items()}}
    report['conditional_contrasts'] = {}
    for reference in ('linear_ols', 'rrr_direct'):
        report['conditional_contrasts'][reference] = {str(h): {
            'recursive_minus_reference_bp': conditional['recursive'][str(h)]-conditional[reference][str(h)],
            'relative_reduction': 1-conditional['recursive'][str(h)]/conditional[reference][str(h)]} for h in HORIZONS}
    json.dumps(report, allow_nan=False)
    return report, errors


def median_range(values):
    """Per-budget summaries of fixed scalar/vector metrics; never omit failed roots."""
    if any(v is None for v in values):
        return {'available': False, 'reason': 'all three fixed roots required'}
    first = values[0]
    if isinstance(first, dict):
        return {k: median_range([v[k] for v in values]) for k in first}
    if isinstance(first, bool):
        return {'true_count': sum(values), 'root_count': len(values)}
    if isinstance(first, list):
        return [median_range([v[i] for v in values]) for i in range(len(first))]
    if isinstance(first, (int, float)):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all():
            return {'available': False, 'reason': 'nonfinite metric'}
        return {'median': np.median(a, axis=0).tolist(), 'min': a.min(axis=0).tolist(), 'max': a.max(axis=0).tolist()}
    return first  # Identical descriptive strings, not measurements.


def split_summary(configurations, split):
    summary = {}
    for budget in BUDGETS:
        configs = [configurations[f'{root}/{budget}'] for root in TRAIN_ROOTS]
        summary[str(budget)] = {'successful_roots': sum(c.get(split, {}).get('status') == 'complete' for c in configs),
                                'metrics': median_range([c.get(split, {}).get('metrics') for c in configs]),
                                'spectrum': median_range([c.get('spectrum') for c in configs]),
                                'fit_seconds_including_probes': median_range([c.get('fit_seconds_including_probes') for c in configs])}
    return summary


def decisions(configurations):
    retention = {}
    for root in TRAIN_ROOTS:
        full = configurations[f'{root}/350']
        retention[str(root)] = {}
        for budget in BUDGETS:
            candidate = configurations[f'{root}/{budget}']
            reports = [c.get('test', {}).get('metrics') for c in (candidate, full)]
            if (any(r is None for r in reports)
                    or any(c.get('validation', {}).get('status') != 'complete' for c in (candidate, full))):
                gate = {'available': False, 'passed': False, 'reason': 'failed/unavailable candidate or same-root full model'}
            else:
                state = [[r['state_inference']['rrr'][s]['rmse_state_units'] for s in STATES] for r in reports]
                conditional = [[r['conditional_spread_response_rmse_bp']['recursive'][str(h)] for h in HORIZONS] for r in reports]
                gate = retention_gate(*state, *conditional, candidate['parameters']['dynamics']['F'])
            retention[str(root)][str(budget)] = gate
    passed = sum(retention[str(root)]['20']['passed'] for root in TRAIN_ROOTS)
    reductions = [(configurations[f'{root}/20'].get('test', {}).get('metrics') or {}).get('conditional_contrasts', {}).get('linear_ols', {}).get('12', {}).get('relative_reduction', np.nan) if configurations[f'{root}/20'].get('validation', {}).get('status') == 'complete' else np.nan for root in TRAIN_ROOTS]
    return {'retention_by_root_budget': retention, 'n20_passing_roots': passed,
            'primary_data_scarcity_signal': passed >= 2, 'separate_n20_comparative_signal': comparative_signal(reductions),
            'full_data_exp004_feasibility': {str(root): (configurations[f'{root}/350'].get('test', {}).get('metrics') or {}).get('exp004_feasibility', {'primary_signal': False, 'available': False}) for root in TRAIN_ROOTS}}


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-005, including partial/failed runs; 115 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-005 code/protocol before running.')
    started = perf_counter()
    result = {'experiment': 'EXP-005', 'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_sample_efficiency.py',
              'protocol': {'training_roots': list(TRAIN_ROOTS), 'nested_first_n_budgets': list(BUDGETS), 'histories_generated_per_training_root': 350,
                           'validation_root': 102, 'fresh_test_root': 115, 'evaluation_histories': 75, 'observations': 100,
                           'origins_inclusive': [3, 87], 'transition_origins_inclusive': [3, 86], 'horizons': list(HORIZONS),
                           'primary_budget': 20, 'primary_required_roots': 2, 'retention_tolerance': 1.25,
                           'fast_eigenvalue_tolerance': .10, 'slow_eigenvalue_tolerance': .03, 'comparative_median_reduction_threshold': .05,
                           'bootstrap_root': 116, 'bootstrap_draws': 2000, 'rank': 2, 'fit': 'independent subset-only RRR four-week objective; unregularized affine lstsq rcond=None; no tuning'},
              'source_sha256': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in (
                  'src/financial_world_model/simulator.py', 'src/financial_world_model/baselines.py', 'src/financial_world_model/reduced_rank.py',
                  'src/financial_world_model/latent_dynamics.py', 'src/financial_world_model/jepa.py', 'docs/exp-003-results.json', 'docs/exp-004-results.json', 'uv.lock')},
              'test_root_status': '115 not generated; 101 and inspected 103/107/108/110 excluded', 'configurations': {}}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    models, probes = {}, {}
    try:
        validation = generate_histories(75, 100, seed=102)
        result['validation_references'] = fixed_references(validation)
        for root in TRAIN_ROOTS:
            training = generate_histories(350, 100, seed=root)
            for budget in BUDGETS:
                key = f'{root}/{budget}'
                record = {'training_root': root, 'histories': budget, 'observations': 100*budget,
                          'dependent_forecast_representation_origins': 85*budget, 'dependent_transition_pairs': 84*budget}
                result['configurations'][key] = record
                fit_started = perf_counter()
                try:
                    y = nested_prefix(training.observations, budget)
                    models[key] = fit_budget(y)
                    probes[key] = fit_probes(models[key], y, training.evaluation_only_states[:budget])
                    record['fit_seconds_including_probes'] = perf_counter()-fit_started
                    record['parameters'] = fitted_record(models[key], probes[key])
                    record['spectrum'] = spectrum(models[key].dynamics.F)
                    record['spectrum']['eigenvalues'].sort(key=lambda v: (v['real'], v['imaginary']))
                    record['fit_status'] = 'complete'
                except Exception as error:
                    models.pop(key, None)
                    probes.pop(key, None)
                    record.update(fit_status='failed; no replacement', fit_failure=repr(error),
                                  fit_seconds_including_probes=perf_counter()-fit_started)
                    record['validation'] = {'status': 'unavailable; fit failed', 'metrics': None}
                    save()
                    continue
                eval_started = perf_counter()
                try:
                    metrics, _ = evaluate(validation, models[key], probes[key], result['validation_references'])
                    record['validation'] = {'status': 'complete', 'metrics': metrics}
                except Exception as error:
                    record['validation'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
                record['validation']['elapsed_seconds'] = perf_counter()-eval_started
                save()
        result['validation_budget_summaries'] = split_summary(result['configurations'], 'validation')
        result['all_fits_and_validation_frozen_before_test'] = True
        save()
        print('All 12 configurations attempted; all validation persisted before root 115.', flush=True)
        result['test_root_status'] = '115 inspected; one common dataset and one evaluation per fixed model; later reuse is benchmark only'
        save()
        test = generate_histories(75, 100, seed=115)
        result['test_references'] = fixed_references(test)
        primary_errors = {}
        for key, record in result['configurations'].items():
            if key not in models:
                record['test'] = {'status': 'unavailable; fit failed', 'metrics': None}
                save()
                continue
            eval_started = perf_counter()
            try:
                metrics, errors = evaluate(test, models[key], probes[key], result['test_references'])
                record['test'] = {'status': 'complete', 'metrics': metrics}
                if record['histories'] == 20 and record['validation']['status'] == 'complete':
                    primary_errors[record['training_root']] = (errors['recursive'][12], errors['linear_ols'][12])
            except Exception as error:
                record['test'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
            record['test']['elapsed_seconds'] = perf_counter()-eval_started
            save()
        result['test_budget_summaries'] = split_summary(result['configurations'], 'test')
        result['decisions'] = decisions(result['configurations'])
        if set(primary_errors) == set(TRAIN_ROOTS):
            result['n20_comparative_bootstrap'] = paired_training_root_bootstrap(
                np.stack([primary_errors[root][0] for root in TRAIN_ROOTS]), np.stack([primary_errors[root][1] for root in TRAIN_ROOTS]))
        else:
            result['n20_comparative_bootstrap'] = {'available': False, 'reason': 'incomplete three-root primary contrast; no roots omitted'}
        result['status'] = 'complete; all fixed outcomes retained without tuning or reruns'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'decisions': result['decisions'], 'bootstrap': result['n20_comparative_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='run failed; retained without rerun', failure=repr(error), elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

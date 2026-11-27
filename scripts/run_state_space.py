"""EXP-006: exactly three deterministic EM fits and one common fresh test."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS, ORIGINS, causal_windows, fit_affine_ols, kalman_filter as known_filter, kalman_forecast
from financial_world_model.jepa import ChannelScaler
from financial_world_model.latent_dynamics import spectrum
from financial_world_model.sample_efficiency import TRAIN_ROOTS, fit_budget, fit_probes
from financial_world_model.simulator import A, H, Q, R, generate_histories
from financial_world_model.state_space import (
    FLOOR, UPDATES, causal_window_posterior, fit_em, forecast, gaussian_spread_score,
    mean_gate, paired_mean_bootstrap, uncertainty_gate,
)
from run_baselines import STATES, discrimination, state_metrics
from run_sample_efficiency import affine_record, evaluate as evaluate_references, fitted_record, fixed_references, median_range, score_predictions

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-006-results.json'
PRIOR = ROOT/'docs/exp-005-results.json'


def verify_reference_parity(actual, stored):
    """Compare all fitted subset-only parameters; never load them into learners."""
    differences = []
    def check(a, b):
        if isinstance(a, dict):
            if set(a) != set(b):
                raise ValueError('EXP-005 parameter keys disagree')
            for key in a:
                check(a[key], b[key])
        else:
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)
            differences.append(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
    check(actual, stored)
    return {'all_parameter_blocks_agree': True, 'max_absolute_difference': max(differences), 'rtol': 1e-11, 'atol': 1e-12}


def raw_training_variances(model, observations):
    x = causal_windows(observations).reshape(len(observations), 85, 12)
    return {h: float(max(np.mean((model.raw[h].predict(x)[..., 0]-observations[:, ORIGINS+h, 0])**2), FLOOR)) for h in HORIZONS}


def native_forecasts(model, scaler, observations):
    means, covariance = causal_window_posterior(model, scaler.transform(causal_windows(observations)))
    forecasts, covariances = {}, {}
    for h in HORIZONS:
        mean, cov = forecast(model, means, covariance, h)
        forecasts[h] = mean*scaler.scale+scaler.mean
        covariances[h] = scaler.scale[:, None]*cov*scaler.scale[None, :]
    return forecasts, covariances, means


def known_uncertainty(histories):
    windows = causal_windows(histories.observations)
    means, initial = known_filter(windows)
    reports = {}
    for h in HORIZONS:
        covariance = initial.copy()
        for _ in range(h):
            covariance = A @ covariance @ A.T+Q
        variance = float((H @ covariance @ H.T+R)[0, 0])
        reports[str(h)] = {'variance_bp_squared': variance, **gaussian_spread_score(
            kalman_forecast(means, h)[..., 0], variance, histories.observations[:, ORIGINS+h, 0])}
    return reports


def evaluate(histories, reference, probes, raw_variances, learned, scaler, probe, fixed):
    refs, ref_errors = evaluate_references(histories, reference, probes, fixed)
    report = {'references': refs, 'state_space': None, 'uncertainty': {'state_space': None, 'raw_ols': {}}}
    x = causal_windows(histories.observations).reshape(len(histories.observations), 85, 12)
    for h in HORIZONS:
        report['uncertainty']['raw_ols'][str(h)] = {'train_residual_variance_bp_squared': raw_variances[h],
            **gaussian_spread_score(reference.raw[h].predict(x)[..., 0], raw_variances[h], histories.observations[:, ORIGINS+h, 0])}
    if learned is None:
        return report, None
    predictions, covariances, means = native_forecasts(learned, scaler, histories.observations)
    scores, errors = score_predictions(histories, {'state_space': predictions})
    truth = histories.evaluation_only_states[:, ORIGINS]
    estimate = probe.predict(means)
    scores['state_inference'] = {'state_space': state_metrics(estimate, truth)}
    scores['mechanism_discrimination'] = {'state_space': discrimination(estimate, truth)}
    scores['conditional_comparisons'] = {name: {str(h): {
        'ratio': scores['conditional_spread_response_rmse_bp']['state_space'][str(h)]/values[str(h)],
        'relative_reduction': 1-scores['conditional_spread_response_rmse_bp']['state_space'][str(h)]/values[str(h)]}
        for h in HORIZONS} for name, values in {
            **refs['conditional_spread_response_rmse_bp'], **fixed['conditional_spread_response_rmse_bp']}.items()}
    scores['state_rmse_ratios_to_known_kalman'] = {s: scores['state_inference']['state_space'][s]['rmse_state_units']/fixed['state_inference']['kalman_known'][s]['rmse_state_units'] for s in STATES}
    report['state_space'] = scores
    report['uncertainty']['state_space'] = {str(h): {'native_observation_covariance': covariances[h].tolist(),
        **gaussian_spread_score(predictions[h][..., 0], covariances[h][0, 0], histories.observations[:, ORIGINS+h, 0])} for h in HORIZONS}
    json.dumps(report, allow_nan=False)
    return report, (errors['state_space'][1], ref_errors['recursive'][1])


def decisions(records):
    gates, coverage = {}, {}
    for root in TRAIN_ROOTS:
        record = records[str(root)]
        metrics = record.get('test', {}).get('metrics')
        if metrics is None or metrics['state_space'] is None:
            gates[str(root)] = {'available': False, 'passed': False, 'reason': 'failed/unavailable fitted model or evaluation'}
            coverage[str(root)] = {'available': False, 'passed': False}
            continue
        errors = [metrics['state_space']['conditional_spread_response_rmse_bp']['state_space'][str(h)] for h in HORIZONS]
        reference = [metrics['references']['conditional_spread_response_rmse_bp']['recursive'][str(h)] for h in HORIZONS]
        gates[str(root)] = mean_gate(record['em']['parameters']['F'], errors, reference)
        values = [metrics['uncertainty']['state_space'][str(h)]['marginal_90_coverage'] for h in HORIZONS]
        coverage[str(root)] = {'available': True, 'passed': uncertainty_gate(values), 'coverages_h1_h4_h12': values}
    count = sum(g['passed'] for g in gates.values())
    return {'mean_gates_by_root': gates, 'primary_passing_roots': count, 'primary_mean_signal': count >= 2,
            'uncertainty_by_root': coverage, 'uncertainty_passing_roots': sum(g['passed'] for g in coverage.values())}


def run():
    if RESULT.exists():
        raise SystemExit('Refusing overwrite of EXP-006, including partial/failing runs; 117 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-006 code/protocol before execution.')
    started = perf_counter()
    result = {'experiment': 'EXP-006', 'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_state_space.py',
              'protocol': {'training_roots': list(TRAIN_ROOTS), 'histories_per_training_root': 20, 'observations': 100,
                           'validation_root': 102, 'fresh_test_root': 117, 'evaluation_histories': 75, 'origins_inclusive': [3, 87],
                           'horizons': list(HORIZONS), 'EM_updates': UPDATES, 'covariance_eigenvalue_floor': FLOOR,
                           'likelihood_coordinates': 'standardized observations, summed over all 20x100 observations',
                           'initializer': 'one deterministic signed observation PCA; within-history zero-intercept score transition',
                           'causal_evaluation': 'reset learned m0/P0 per four-observation window; no smoothing',
                           'primary': 'at least 2/3 roots stable with h1 conditional RMSE <=.95 recursive RRR and h4/h12 <=1.25 recursive RRR',
                           'uncertainty': 'all marginal spread coverages in [.85,.95]; 90% normal intervals with measurement noise',
                           'bootstrap_root': 118, 'bootstrap_draws': 2000},
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
                  'docs/exp-005-results.json', 'src/financial_world_model/simulator.py', 'src/financial_world_model/sample_efficiency.py',
                  'src/financial_world_model/reduced_rank.py', 'src/financial_world_model/latent_dynamics.py', 'src/financial_world_model/baselines.py', 'src/financial_world_model/jepa.py', 'uv.lock')},
              'test_root_status': '117 not generated; inspected 103/107/108/110/115 excluded', 'training_runs': {}}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    prior = json.loads(PRIOR.read_text())
    references, ref_probes, variances, models, scalers, probes = {}, {}, {}, {}, {}, {}
    try:
        validation = generate_histories(75, 100, seed=102)
        result['validation_fixed_references'] = fixed_references(validation)
        result['validation_known_uncertainty'] = known_uncertainty(validation)
        for root in TRAIN_ROOTS:
            key = str(root)
            record = {'training_root': root, 'histories': 20, 'observations': 2000,
                      'likelihood_transitions': 1980, 'reference_origins': 1700, 'reference_transition_pairs': 1680}
            result['training_runs'][key] = record
            training = generate_histories(20, 100, seed=root)
            y = training.observations
            fit_started = perf_counter()
            try:
                references[root] = fit_budget(y)
                ref_probes[root] = fit_probes(references[root], y, training.evaluation_only_states)
                record['reference_parameters'] = fitted_record(references[root], ref_probes[root])
                record['reference_parity'] = verify_reference_parity(record['reference_parameters'], prior['configurations'][f'{root}/20']['parameters'])
                variances[root] = raw_training_variances(references[root], y)
                record['raw_ols_train_spread_variances'] = {str(h): v for h, v in variances[root].items()}
                record['reference_fit_status'] = 'complete'
            except Exception as error:
                record.update(reference_fit_status='failed; retained without replacement', reference_failure=repr(error))
            record['reference_fit_seconds'] = perf_counter()-fit_started
            em_started = perf_counter()
            try:
                scaler = ChannelScaler.fit(y)
                scalers[root] = scaler
                record['channel_scaler'] = {'mean': scaler.mean.tolist(), 'scale': scaler.scale.tolist()}
                def progress(trace):
                    record['em'] = trace
                    save()
                models[root] = fit_em(scaler.transform(y), progress)
                means, _ = causal_window_posterior(models[root], scaler.transform(causal_windows(y)))
                probes[root] = fit_affine_ols(means.reshape(-1, 2), training.evaluation_only_states[:, ORIGINS].reshape(-1, 2))
                record['state_space_evaluation_only_probe'] = affine_record(probes[root])
                record['spectrum'] = spectrum(models[root].F)
                record['spectrum']['eigenvalues'].sort(key=lambda v: (v['real'], v['imaginary']))
                record['em_fit_status'] = 'complete; 30 updates, no selection'
            except Exception as error:
                models.pop(root, None)
                record.update(em_fit_status='failed; no restart', em_failure=repr(error))
            record['em_fit_and_probe_seconds'] = perf_counter()-em_started
            eval_started = perf_counter()
            try:
                if record['reference_fit_status'] != 'complete':
                    raise ValueError('References unavailable; no replacement fits')
                metrics, _ = evaluate(validation, references[root], ref_probes[root], variances[root], models.get(root), scalers.get(root), probes.get(root), result['validation_fixed_references'])
                record['validation'] = {'status': 'complete' if models.get(root) is not None else 'partial; EM failed', 'metrics': metrics}
            except Exception as error:
                record['validation'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
            record['validation']['elapsed_seconds'] = perf_counter()-eval_started
            save()
        result['validation_summary'] = median_range([r['validation']['metrics'] for r in result['training_runs'].values()])
        result['all_fits_and_validation_persisted_before_test'] = True
        save()
        print('Three fixed fits attempted; all validation persisted before root 117.', flush=True)
        result['test_root_status'] = '117 inspected; one common generation/evaluation; subsequent reuse is benchmark only'
        save()
        test = generate_histories(75, 100, seed=117)
        result['test_fixed_references'] = fixed_references(test)
        result['test_known_uncertainty'] = known_uncertainty(test)
        errors = {}
        for root in TRAIN_ROOTS:
            record = result['training_runs'][str(root)]
            eval_started = perf_counter()
            try:
                if record['reference_fit_status'] != 'complete':
                    raise ValueError('References unavailable')
                metrics, paired = evaluate(test, references[root], ref_probes[root], variances[root], models.get(root), scalers.get(root), probes.get(root), result['test_fixed_references'])
                record['test'] = {'status': 'complete' if paired is not None else 'partial; EM failed', 'metrics': metrics}
                if paired is not None:
                    errors[root] = paired
            except Exception as error:
                record['test'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
            record['test']['elapsed_seconds'] = perf_counter()-eval_started
            save()
        result['test_summary'] = median_range([r['test']['metrics'] for r in result['training_runs'].values()])
        result['spectrum_summary'] = median_range([r.get('spectrum') for r in result['training_runs'].values()])
        result['decisions'] = decisions(result['training_runs'])
        result['h1_conditional_bootstrap'] = paired_mean_bootstrap(np.stack([errors[root][0] for root in TRAIN_ROOTS]), np.stack([errors[root][1] for root in TRAIN_ROOTS])) if set(errors) == set(TRAIN_ROOTS) else {'available': False, 'reason': 'all three fixed fits/contrasts required; no omitted roots'}
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        result['status'] = 'complete; all outcomes retained regardless of scientific gates'
        save()
        print(json.dumps({'decisions': result['decisions'], 'bootstrap': result['h1_conditional_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='run failed; retained without rerun', failure=repr(error), elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

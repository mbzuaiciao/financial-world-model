"""EXP-007: fixed mean parity, three residual laws, one common fresh test."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS, ORIGINS, causal_windows, kalman_filter, kalman_forecast
from financial_world_model.sample_efficiency import TRAIN_ROOTS, fit_budget
from financial_world_model.simulator import A, C, H, Q, R, generate_histories
from financial_world_model.stochastic_residuals import (
    covariance_info, feasibility_gate, fit_residual_law, gaussian_score,
    paired_nll_bootstrap, residual_diagnostics, second_moment, spread_path,
)
from run_baselines import error_metrics
from run_sample_efficiency import fitted_record, median_range
from run_state_space import verify_reference_parity

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-007-results.json'
PRIOR = ROOT/'docs/exp-005-results.json'


def mean_parameters(model):
    record = fitted_record(model, {})
    record.pop('evaluation_only_state_probes')
    return record


def parameter_hash(model):
    return hashlib.sha256(json.dumps(mean_parameters(model), sort_keys=True, allow_nan=False).encode()).hexdigest()


def raw_variances(model, observations):
    x = causal_windows(observations).reshape(len(observations), 85, 12)
    # Store unfloored MSE; the one fixed scoring floor is applied/reported downstream.
    return {h: float(np.mean((observations[:, ORIGINS+h, 0]-model.raw[h].predict(x)[..., 0])**2)) for h in HORIZONS}


def point_report(histories, predictions):
    """Hidden truth/true dynamics are evaluation only, after predictions exist."""
    truth = histories.evaluation_only_states[:, ORIGINS]
    return {str(h): {'realized_spread_errors_bp': error_metrics(prediction-histories.observations[:, ORIGINS+h, 0]),
                     'conditional_spread_rmse_bp': error_metrics(prediction-(C[0]+truth @ (H[0] @ np.linalg.matrix_power(A, h))))['rmse']}
            for h, prediction in predictions.items()}


def known_reference(histories):
    means, covariance = kalman_filter(causal_windows(histories.observations))
    predictions = {h: kalman_forecast(means, h)[..., 0] for h in HORIZONS}
    metrics = {}
    for h in HORIZONS:
        future_cov = covariance.copy()
        for _ in range(h):
            future_cov = A @ future_cov @ A.T+Q
        variance = float((H @ future_cov @ H.T+R)[0, 0])
        metrics[str(h)], _ = gaussian_score(predictions[h], variance, histories.observations[:, ORIGINS+h, 0])
    return {'point': point_report(histories, predictions), 'marginal_gaussian': metrics,
            'information': 'true parameters/prior; same causal four-observation window; measurement noise included'}


def evaluate(histories, model, law, raw_mse):
    means = spread_path(model, histories.observations)
    original = model.predict(histories.observations)
    max_difference = max(float(np.max(abs(means[..., h-1]-original['recursive'][h][..., 0]))) for h in HORIZONS)
    for h in HORIZONS:
        np.testing.assert_allclose(means[..., h-1], original['recursive'][h][..., 0], rtol=1e-13, atol=1e-12)
    realized = np.stack([histories.observations[:, ORIGINS+h, 0] for h in range(1, 13)], axis=-1)
    report = {'mean_preservation': {'h1_h4_h12_match': True, 'maximum_absolute_difference_bp': max_difference},
              'point': {'recursive_shared_by_covariance_models': point_report(histories, {h: means[..., h-1] for h in HORIZONS}),
                        'raw_ols': point_report(histories, {h: original['linear_ols'][h][..., 0] for h in HORIZONS})},
              'marginal_gaussian': {}, 'path_sum_12w': {}, 'residual_diagnostics': residual_diagnostics(model, histories.observations)}
    nlls = {}
    empirical = second_moment(realized-means)  # Evaluation only; never updates fitted covariances.
    report['empirical_error_second_moment'] = empirical.tolist()
    denominator = float(np.linalg.norm(empirical, 'fro'))
    if denominator <= 0:
        raise ValueError('Undefined normalized covariance diagnostic')
    for name, covariance in [('propagated', law.propagated_spread_covariance), ('direct_same_mean', law.direct_spread_second_moment)]:
        report['marginal_gaussian'][name], nlls[name] = {}, {}
        for h in HORIZONS:
            report['marginal_gaussian'][name][str(h)], nlls[name][h] = gaussian_score(means[..., h-1], covariance[h-1, h-1], realized[..., h-1])
        score, _ = gaussian_score(means.sum(axis=-1), float(covariance.sum()), realized.sum(axis=-1))
        report['path_sum_12w'][name] = {
            **score, 'scalar_sum_unit': 'bp-weeks', 'width_unit': 'bp-weeks',
            'normalized_frobenius_error_vs_empirical_second_moment': float(np.linalg.norm(covariance-empirical, 'fro')/denominator)}
    report['marginal_gaussian']['raw_ols'] = {str(h): gaussian_score(original['linear_ols'][h][..., 0], raw_mse[h], realized[..., h-1])[0] for h in HORIZONS}
    report['propagated_minus_direct_nll'] = {str(h): float(np.mean(nlls['propagated'][h]-nlls['direct_same_mean'][h])) for h in HORIZONS}
    report['scalar_variance_floor_applications'] = sum(int(score['scalar_floor_applied']) for scores in report['marginal_gaussian'].values() for score in scores.values())+sum(int(score['scalar_floor_applied']) for score in report['path_sum_12w'].values())
    json.dumps(report, allow_nan=False)
    return report, nlls['propagated'][12]-nlls['direct_same_mean'][12]


def decisions(records):
    gates = {}
    for root in TRAIN_ROOTS:
        metrics = records[str(root)].get('test', {}).get('metrics')
        if metrics is None:
            gates[str(root)] = {'available': False, 'passed': False, 'reason': 'failed/unavailable fixed configuration'}
        else:
            gates[str(root)] = feasibility_gate(
                [metrics['marginal_gaussian']['propagated'][str(h)]['coverage_90'] for h in HORIZONS],
                [metrics['propagated_minus_direct_nll'][str(h)] for h in HORIZONS])
    count = sum(gate['passed'] for gate in gates.values())
    return {'by_root': gates, 'passing_roots': count, 'primary_feasibility_signal': count >= 2,
            'interpretation': 'provisional covariance noninferiority; mean preservation is correctness only'}


def run():
    if RESULT.exists():
        raise SystemExit('Refusing overwrite of EXP-007, including failed/partial records; 119 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-007 implementation/protocol before execution.')
    started = perf_counter()
    result = {'experiment': 'EXP-007', 'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_stochastic_residuals.py',
              'protocol': {'training_roots': list(TRAIN_ROOTS), 'histories': 20, 'observations': 100,
                           'validation_root': 102, 'fresh_test_root': 119, 'evaluation_histories': 75,
                           'origins_inclusive': [3, 87], 'paired_residual_origins_inclusive': [3, 86], 'horizons': list(HORIZONS), 'path_weeks': 12,
                           'joint_covariance': 'centered population covariance of paired [u1,u2,e] over 84N rows',
                           'direct_covariance': 'uncentered spread forecast error second moment, 85N rows, identical recursive means',
                           'initial_encoded_covariance': 0, 'scalar_scoring_floor': 1e-6,
                           'primary': '>=2/3 roots: all propagated coverage in [.85,.95] and h12 NLL excess vs direct <=.01',
                           'bootstrap_root': 120, 'bootstrap_draws': 2000, 'mean_refits': 'one unchanged EXP-005 fit_budget per root; parameter parity; no probes/hidden-label fitting'},
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
                  'docs/exp-005-results.json', 'docs/exp-006-results.json', 'src/financial_world_model/simulator.py',
                  'src/financial_world_model/reduced_rank.py', 'src/financial_world_model/latent_dynamics.py',
                  'src/financial_world_model/sample_efficiency.py', 'src/financial_world_model/baselines.py',
                  'src/financial_world_model/state_space.py', 'src/financial_world_model/jepa.py', 'uv.lock')},
              'test_root_status': '119 not generated; inspected 103/107/108/110/115/117 excluded', 'training_runs': {}}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    models, laws, raw_mse = {}, {}, {}
    try:
        prior = json.loads(PRIOR.read_text())
        validation = generate_histories(75, 100, seed=102)
        result['validation_known_reference'] = known_reference(validation)
        for root in TRAIN_ROOTS:
            record = {'training_root': root, 'histories': 20, 'observations': 2000, 'paired_residual_rows': 1680, 'direct_error_vector_rows': 1700}
            result['training_runs'][str(root)] = record
            training = generate_histories(20, 100, seed=root)
            y = training.observations
            fit_started = perf_counter()
            try:
                models[root] = fit_budget(y)
                record['mean_parameters'] = mean_parameters(models[root])
                stored = {key: value for key, value in prior['configurations'][f'{root}/20']['parameters'].items() if key != 'evaluation_only_state_probes'}
                record['mean_parameter_parity'] = verify_reference_parity(record['mean_parameters'], stored)
                record['frozen_mean_parameter_hash'] = parameter_hash(models[root])
                record['mean_fit_seconds'] = perf_counter()-fit_started
                covariance_started = perf_counter()
                laws[root] = fit_residual_law(models[root], y)
                raw_mse[root] = raw_variances(models[root], y)
                record['covariance_fit_seconds_including_raw_mse'] = perf_counter()-covariance_started
                record['covariance_parameters'] = {key: value.tolist() for key, value in vars(laws[root]).items()}
                record['covariance_checks'] = {name: covariance_info(matrix) for name, matrix in (
                    ('joint', laws[root].joint_covariance), ('propagated', laws[root].propagated_spread_covariance), ('direct', laws[root].direct_spread_second_moment))}
                record['train_raw_ols_spread_mse'] = {str(h): value for h, value in raw_mse[root].items()}
                record['train_residual_diagnostics'] = residual_diagnostics(models[root], y)
                if parameter_hash(models[root]) != record['frozen_mean_parameter_hash']:
                    raise ValueError('Frozen mean parameters changed during covariance fitting')
                record['fit_status'] = 'complete; means frozen; one joint covariance and one direct second moment'
            except Exception as error:
                models.pop(root, None)
                record.update(fit_status='failed; retained without replacement', fit_failure=repr(error), elapsed_fit_seconds=perf_counter()-fit_started)
                record['validation'] = {'status': 'unavailable; fit failed', 'metrics': None}
                save()
                continue
            eval_started = perf_counter()
            try:
                metrics, _ = evaluate(validation, models[root], laws[root], raw_mse[root])
                record['validation'] = {'status': 'complete', 'metrics': metrics}
            except Exception as error:
                record['validation'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
            record['validation']['elapsed_seconds'] = perf_counter()-eval_started
            save()
        result['validation_summary'] = median_range([r['validation']['metrics'] for r in result['training_runs'].values()])
        result['all_fits_and_validation_persisted_before_test'] = True
        save()
        print('Three fixed fits attempted; all validation persisted before root 119.', flush=True)
        result['test_root_status'] = '119 inspected; one common dataset/evaluation; later reuse is benchmark only'
        save()
        test = generate_histories(75, 100, seed=119)
        result['test_known_reference'] = known_reference(test)
        differences = {}
        for root in TRAIN_ROOTS:
            record = result['training_runs'][str(root)]
            if root not in models:
                record['test'] = {'status': 'unavailable; fit failed', 'metrics': None}
                save()
                continue
            eval_started = perf_counter()
            try:
                metrics, difference = evaluate(test, models[root], laws[root], raw_mse[root])
                if parameter_hash(models[root]) != record['frozen_mean_parameter_hash']:
                    raise ValueError('Frozen mean parameters changed during evaluation')
                record['test'] = {'status': 'complete', 'metrics': metrics}
                record['mean_parameters_unchanged'] = True
                differences[root] = difference
            except Exception as error:
                record['test'] = {'status': 'failed; retained', 'failure': repr(error), 'metrics': None}
            record['test']['elapsed_seconds'] = perf_counter()-eval_started
            save()
        result['test_summary'] = median_range([r['test']['metrics'] for r in result['training_runs'].values()])
        result['decisions'] = decisions(result['training_runs'])
        result['h12_nll_bootstrap'] = paired_nll_bootstrap(np.stack([differences[root] for root in TRAIN_ROOTS])) if set(differences) == set(TRAIN_ROOTS) else {'available': False, 'reason': 'all three fixed contrasts required; no omitted failures'}
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        result['status'] = 'complete; all outcomes retained, no tuning or scientific reruns'
        save()
        print(json.dumps({'decisions': result['decisions'], 'bootstrap': result['h12_nll_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='run failed; retained without rerun', failure=repr(error), elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

"""EXP-012: one A fit/calibration, three frozen-world tests, one bootstrap."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from types import MappingProxyType

import numpy as np

from financial_world_model import coupled_world, simulator, threshold_world
from financial_world_model.baselines import HORIZONS
from financial_world_model.reliability_monitor import (
    MONITORED_ORIGINS, SCORE_NAMES, ResidualMonitor, auroc, calibrate, detection_gate,
    error_group, independent_alert_bootstrap, reliability_report, score_summary,
)
from financial_world_model.sample_efficiency import fit_budget, require_finite_arrays
from run_sample_efficiency import fitted_record

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-012-results.json'
WORLDS = {'A': (138, simulator), 'B': (139, coupled_world), 'C': (140, threshold_world)}


def model_parameters(model):
    parameters = fitted_record(model, {})
    parameters.pop('evaluation_only_state_probes')
    return parameters


def frozen_record(model, monitor, thresholds):
    return {'model': model_parameters(model), 'monitor': {k: v.tolist() for k, v in vars(monitor).items()},
            'calibration_thresholds': {name: dict(values) for name, values in thresholds.items()}}


def parameter_hash(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze_model(model):
    for item in (model.encoder, model.rrr, model.dynamics, *model.direct.values(), *model.raw.values()):
        for array in vars(item).values():
            if isinstance(array, np.ndarray):
                array.setflags(write=False)


def predict_and_monitor(observations, model, monitor, thresholds):
    """Observations only; no world identity, hidden states or true parameters."""
    z = model.encoder.encode(observations, MONITORED_ORIGINS)
    predictions = {h: model.dynamics.forecast(z, h) for h in HORIZONS}
    scores = monitor.scores(observations, model)
    require_finite_arrays(*predictions.values(), *scores.values())
    alerts = {name: values > thresholds[name]['95'] for name, values in scores.items()}
    return predictions, scores, alerts


def conditional_truth(states, horizon, world):
    """Evaluation only; each world's exact stochastic conditional expectation."""
    if world == 'A':
        return simulator.C+states @ (simulator.H @ np.linalg.matrix_power(simulator.A, horizon)).T
    if world == 'B':
        return coupled_world.conditional_response(states, horizon)
    if world == 'C':
        return threshold_world.conditional_response(states, horizon)
    raise ValueError('Unknown evaluation world')


def evaluate(histories, world, model, monitor, thresholds):
    predictions, scores, flags = predict_and_monitor(histories.observations, model, monitor, thresholds)
    # No hidden-state access before every score, alert and forecast exists.
    truth = histories.evaluation_only_states[:, MONITORED_ORIGINS]
    conditional, realized = {}, {}
    report = {'all_finite': True, 'forecast_spread': {}, 'scores': {}, 'reliability': {}}
    for h in HORIZONS:
        conditional[h] = predictions[h][..., 0]-conditional_truth(truth, h, world)[..., 0]
        realized[h] = predictions[h][..., 0]-histories.observations[:, MONITORED_ORIGINS+h, 0]
        report['forecast_spread'][str(h)] = error_group(conditional[h], realized[h], np.ones(scores[SCORE_NAMES[0]].shape, bool))
    for name in SCORE_NAMES:
        report['scores'][name] = score_summary(scores[name], thresholds[name]['95'])
        report['reliability'][name] = reliability_report(scores[name], thresholds[name], conditional[12], realized[12])
    json.dumps(report, allow_nan=False)
    return report, scores, flags


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-012 including partial/failed runs; fresh roots may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-012 implementation/protocol before scientific execution.')
    started = perf_counter()
    paths = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    result = {'experiment': 'EXP-012', 'status': 'started; no replacement run',
        'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_reliability_monitor.py',
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': version('torch'),
                        'pytest': version('pytest'), 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
        'protocol': {'train_A': [136, 350], 'calibration_A': [137, 75], 'test_A': [138, 75],
            'test_B': [139, 75], 'test_C': [140, 75], 'observations_per_history': 100, 'world_C_burn_in': 400,
            'training_origins_inclusive': [3, 87], 'monitored_origins_inclusive': [15, 87],
            'residual_lookback': 12, 'residual_origins': 't-12..t-1', 'matched_observation_timestamps': 't-11..t',
            'residual_matrix': 'uncentered native-channel population second moment, training k3..87',
            'marginal_matrix': 'centered population covariance of all training observations',
            'alert_rule': 'score strictly greater than A137 pooled linear95th percentile',
            'descriptive_risk_coverage_percentiles': [50, 75, 90, 95], 'horizons': [1, 4, 12],
            'detection_gate': 'A false-alert<=.10 AND B alert>=.50 AND C alert>=.50; all finite',
            'bootstrap_root': 141, 'bootstrap_draws': 2000, 'bootstrap_contrast': 'residual C alert fraction minus A false-alert fraction; independent histories'},
        'test_root_status': {world: f'{seed} not generated' for world, (seed, _) in WORLDS.items()},
        'tests': {}, 'failures': [],
        'limitations': ['stationary worlds, no change point, adaptation, or identification of changed law',
            'structural shifts also change stationary observation distributions',
            'pooled overlapping origins are dependent; fractions are not episode-level alarm probabilities',
            'prediction residuals include innovation/measurement noise; same-sample training moments can be optimistic',
            'distributional mismatch detection need not predict individual conditional error',
            'fixed lookback/score and informative proxies; no alternative monitor or threshold selection',
            'bootstrap conditions on fitted model/calibration, excluding training/calibration/parameter uncertainty',
            'no Bayesian structural uncertainty, causal discovery, intervention or real-market validity',
            'single CPU run timings excluding imports, no controlled benchmark or peak-memory measurement']}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    try:
        clock = perf_counter()
        training = simulator.generate_histories(350, 100, seed=136)
        result['training_simulation_seconds'] = perf_counter()-clock
        clock = perf_counter()
        model = fit_budget(training.observations)
        freeze_model(model)
        result['mean_fit_seconds'] = perf_counter()-clock
        result['model_parameters'] = model_parameters(model)
        mean_hash = parameter_hash(result['model_parameters'])
        result['frozen_mean_sha256'] = mean_hash
        result['mean_arrays_read_only_before_monitor_fit'] = True
        save()
        clock = perf_counter()
        monitor, result['training_matrix_diagnostics'] = ResidualMonitor.fit(training.observations, model)
        result['monitor_fit_seconds'] = perf_counter()-clock
        result['monitor_parameters'] = {k: v.tolist() for k, v in vars(monitor).items()}
        assert parameter_hash(model_parameters(model)) == mean_hash
        result['mean_unchanged_after_monitor_fit'] = True
        save()
        clock = perf_counter()
        calibration = simulator.generate_histories(75, 100, seed=137)
        result['calibration_simulation_seconds'] = perf_counter()-clock
        clock = perf_counter()
        calibration_scores = monitor.scores(calibration.observations, model)
        thresholds = MappingProxyType({k: MappingProxyType(v) for k, v in calibrate(calibration_scores).items()})
        result['calibration'] = {name: score_summary(values, thresholds[name]['95']) for name, values in calibration_scores.items()}
        result['frozen_parameters'] = frozen_record(model, monitor, thresholds)
        frozen_hash = parameter_hash(result['frozen_parameters'])
        result['frozen_model_monitor_threshold_sha256'] = frozen_hash
        result['calibration_scoring_seconds'] = perf_counter()-clock
        result['calibration_persisted_before_tests'] = True
        save()
        print(json.dumps({'calibration': result['calibration'], 'frozen_sha256': frozen_hash}), flush=True)
        all_scores, all_flags = {}, {}
        for world, (seed, generator) in WORLDS.items():
            result['test_root_status'][world] = f'{seed} inspected; one generation/evaluation; later use is benchmark only'
            save()
            clock = perf_counter()
            try:
                histories = generator.generate_histories(75, 100, seed=seed)
                result.setdefault('test_simulation_seconds', {})[world] = perf_counter()-clock
                clock = perf_counter()
                report, scores, flags = evaluate(histories, world, model, monitor, thresholds)
                result['tests'][world] = report
                all_scores[world], all_flags[world] = scores, flags
                assert parameter_hash(frozen_record(model, monitor, thresholds)) == frozen_hash
                result['tests'][world]['frozen_parameters_unchanged'] = True
            except Exception as error:
                result['failures'].append({'stage': f'test_{world}', 'error': repr(error), 'replacement': False})
                result['tests'][world] = {'all_finite': False, 'failure': repr(error)}
                all_scores.pop(world, None); all_flags.pop(world, None)
            result.setdefault('test_scoring_seconds', {})[world] = perf_counter()-clock
            save()
        result['detection_decisions'] = {name: detection_gate([
            result['tests'][world].get('scores', {}).get(name, {}).get('alert_fraction') for world in WORLDS]) for name in SCORE_NAMES}
        result['world_discrimination_auroc'] = {name: {f'{world}_versus_A': auroc(all_scores[world][name], all_scores['A'][name])
            if world in all_scores and 'A' in all_scores else None for world in ('B', 'C')} for name in SCORE_NAMES}
        clock = perf_counter()
        result['residual_C_minus_A_bootstrap'] = (independent_alert_bootstrap(all_flags['C'][SCORE_NAMES[0]], all_flags['A'][SCORE_NAMES[0]])
            if 'A' in all_flags and 'C' in all_flags else {'available': False, 'reason': 'required A/C outcome failed; no replacement'})
        result['bootstrap_seconds'] = perf_counter()-clock
        assert parameter_hash(frozen_record(model, monitor, thresholds)) == frozen_hash
        result['all_parameters_unchanged_after_evaluation'] = True
        result['status'] = 'complete; all outcomes including failures retained; no tuning or rerun'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'decisions': result['detection_decisions'], 'auroc': result['world_discrimination_auroc'],
                          'bootstrap': result['residual_C_minus_A_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
                      elapsed_seconds_excluding_imports=perf_counter()-started)
        result['detection_decisions'] = {name: detection_gate([None]*3) for name in SCORE_NAMES}
        save()
        raise


if __name__ == '__main__':
    run()

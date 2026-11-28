"""EXP-010: one reproduced mean fit, one covariance, one fresh closure test."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS, ORIGINS
from financial_world_model.gaussian_moments import (
    GaussianQuadratic, closure_forecast, decisions, paired_bootstrap, residual_diagnostics,
)
from financial_world_model.sample_efficiency import fit_budget
from financial_world_model.threshold_world import QuadraticTransition, conditional_response, generate_histories, rollout_forecast
from run_baselines import CHANNELS
from run_sample_efficiency import fitted_record
from run_threshold_world import error_metrics, subset_metrics

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-010-results.json'
PRIOR = ROOT/'docs/exp-009-results.json'


def mean_parameters(model, quadratic):
    parameters = fitted_record(model, {})
    parameters.pop('evaluation_only_state_probes')
    parameters['quadratic_transition'] = {k: v.tolist() for k, v in vars(quadratic).items()}
    return parameters


def parameter_hash(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_parameter_parity(parameters, prior):
    """Prior values are verification only; never inputs to reproduction fitting."""
    expected = {k: prior[k] for k in parameters}
    scalars, largest, exact = 0, 0., True
    def compare(a, b):
        nonlocal scalars, largest, exact
        if isinstance(a, dict):
            if set(a) != set(b):
                raise ValueError('Parameter record keys differ')
            for key in a:
                compare(a[key], b[key])
        else:
            a, b = np.asarray(a), np.asarray(b)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
            scalars += a.size
            largest = max(largest, float(np.max(np.abs(a-b))))
            exact = exact and np.array_equal(a, b)
    compare(parameters, expected)
    return {'passed': True, 'rtol': 1e-12, 'atol': 1e-12, 'scalar_values_checked': scalars,
            'maximum_absolute_difference': largest, 'all_values_bitwise_equal': bool(exact),
            'reproduced_sha256': parameter_hash(parameters), 'committed_subset_sha256': parameter_hash(expected),
            'blocks': list(parameters)}


def freeze_arrays(model, quadratic):
    for item in (model.encoder, model.rrr, model.dynamics, quadratic, *model.direct.values(), *model.raw.values()):
        for array in vars(item).values():
            if isinstance(array, np.ndarray):
                array.setflags(write=False)


def predict(observations, model, quadratic, V):
    predictions = model.predict(observations)
    predictions['quadratic_point'], predictions['gaussian_closure'] = {}, {}
    z = model.encoder.encode(observations)
    gaussian = GaussianQuadratic.from_transition(quadratic)
    next_mean, next_cov = gaussian.step(z, np.zeros(z.shape+(2,)), V)
    np.testing.assert_allclose(next_mean, quadratic.step(z), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(next_cov, np.broadcast_to(V, next_cov.shape), rtol=1e-12, atol=1e-12)
    diagnostics = {'first_latent_transition_mean_parity': True, 'first_latent_covariance_equals_V': True,
                   'quadratic_point_rollouts': {}, 'closure_rollouts': {}}
    for h in HORIZONS:
        predictions['quadratic_point'][h], diagnostics['quadratic_point_rollouts'][str(h)] = rollout_forecast(
            z, h, quadratic.step, model.dynamics.G, model.dynamics.d)
        predictions['gaussian_closure'][h], diagnostics['closure_rollouts'][str(h)] = closure_forecast(
            z, h, gaussian, V, model.dynamics.G, model.dynamics.d)
    finite = {k: {str(h): bool(p is not None and np.isfinite(p).all()) for h, p in forecasts.items()}
              for k, forecasts in predictions.items()}
    diagnostics['finite_forecasts'] = finite
    diagnostics['all_forecasts_finite'] = all(all(v.values()) for v in finite.values())
    parity = all(finite[k]['1'] for k in ('recursive', 'quadratic_point', 'gaussian_closure'))
    if parity:
        np.testing.assert_array_equal(predictions['recursive'][1], predictions['quadratic_point'][1])
        np.testing.assert_array_equal(predictions['recursive'][1], predictions['gaussian_closure'][1])
    diagnostics['h1_parity'] = parity
    return predictions, diagnostics


def report_decisions(report, finite_all):
    conditional = report['conditional_spread_rmse_bp']
    return decisions(*[[conditional[k][str(h)] for h in HORIZONS]
                       for k in ('gaussian_closure', 'quadratic_point', 'recursive')], finite_all)


def evaluate(histories, model, quadratic, V):
    predictions, diagnostics = predict(histories.observations, model, quadratic, V)
    z = model.encoder.encode(histories.observations)
    _, residuals = residual_diagnostics(z, quadratic)  # Evaluation-only; never replace V.
    truth = histories.evaluation_only_states[:, ORIGINS]  # All predictions already exist.
    masks = {'liquidity_ge_1': truth[..., 1] >= 1, 'liquidity_lt_1': truth[..., 1] < 1}
    targets = {h: conditional_response(truth, h)[..., 0] for h in HORIZONS}
    report, errors = {'prediction_diagnostics': diagnostics, 'residual_diagnostics': residuals,
        'forecast': {}, 'conditional_spread_rmse_bp': {}, 'closure_minus_point_mean_spread_bp': {}}, {}
    for k, forecasts in predictions.items():
        report['forecast'][k], report['conditional_spread_rmse_bp'][k], errors[k] = {}, {}, {}
        for h, prediction in forecasts.items():
            if not diagnostics['finite_forecasts'][k][str(h)]:
                report['forecast'][k][str(h)] = {'available': False, 'reason': 'failed propagation; no replacement'}
                report['conditional_spread_rmse_bp'][k][str(h)] = None
                continue
            realized = prediction-histories.observations[:, ORIGINS+h]
            conditional = prediction[..., 0]-targets[h]
            errors[k][h] = conditional
            report['conditional_spread_rmse_bp'][k][str(h)] = error_metrics(conditional)['rmse']
            report['forecast'][k][str(h)] = {'available': True,
                'realized_channels': {c: {**error_metrics(realized[..., j]), 'signed_mean_bias': float(realized[..., j].mean())}
                                      for j, c in enumerate(CHANNELS)},
                'conditional_spread_signed_mean_bias_bp': float(conditional.mean()),
                'spread_by_liquidity': {name: subset_metrics(realized[..., 0], conditional, mask) for name, mask in masks.items()}}
    for h in HORIZONS:
        if all(diagnostics['finite_forecasts'][k][str(h)] for k in ('gaussian_closure', 'quadratic_point')):
            report['closure_minus_point_mean_spread_bp'][str(h)] = float((predictions['gaussian_closure'][h][..., 0]-predictions['quadratic_point'][h][..., 0]).mean())
        else:
            report['closure_minus_point_mean_spread_bp'][str(h)] = None
    report['decisions'] = report_decisions(report, diagnostics['all_forecasts_finite'])
    json.dumps(report, allow_nan=False)
    return report, errors


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-010 including partial/failed runs; root129 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-010 implementation/protocol before scientific execution.')
    started = perf_counter()
    paths = sorted([str(p.relative_to(ROOT)) for folder in ('src', 'scripts', 'tests') for p in (ROOT/folder).rglob('*.py')]
                   +['AGENTS.md', 'docs/exp-010.md', 'docs/research-synthesis.md', 'docs/exp-007.md', 'docs/exp-008.md',
                     'docs/exp-009.md', 'docs/exp-009-results.json', 'pyproject.toml', 'uv.lock'])
    result = {'experiment': 'EXP-010', 'status': 'started; no replacement run',
              'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': version('torch'),
                              'pytest': version('pytest'), 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_gaussian_moments.py',
              'protocol': {'train': [125, 350], 'validation': [126, 75], 'test': [129, 75], 'retained_observations': 100,
                           'burn_in_transitions': 400, 'origins_inclusive': [3, 87], 'transition_origins_inclusive': [3, 86],
                           'horizons': [1, 4, 12], 'initial_encoded_covariance': 'zero', 'mechanistic_h12_reduction': .25,
                           'practical_h12_reduction': .05, 'h4_tolerance': 1.05, 'bootstrap_root': 130, 'bootstrap_draws': 2000,
                           'psd_tolerance': '100*float64_eps*dimension*max(1,spectral_norm); symmetrize only; no projection/floor',
                           'innovation_law': 'zero-mean iid Gaussian; one centered train population covariance; no residual-mean correction'},
              'test_root_status': '129 not generated'}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    try:
        prior = json.loads(PRIOR.read_text())
        training = generate_histories(350, 100, seed=125)
        clock = perf_counter()
        model = fit_budget(training.observations)
        quadratic = QuadraticTransition.fit(model.encoder.encode(training.observations))
        result['mean_reproduction_fit_seconds'] = perf_counter()-clock
        result['parameters'] = mean_parameters(model, quadratic)
        result['parameter_parity'] = verify_parameter_parity(result['parameters'], prior['parameters'])
        frozen_hash = parameter_hash(result['parameters'])
        result['frozen_mean_parameter_sha256'] = frozen_hash
        freeze_arrays(model, quadratic)
        result['mean_arrays_read_only_before_covariance'] = True
        save()  # Freeze and parity persist before adding any uncertainty.
        clock = perf_counter()
        V, result['training_residual_diagnostics'] = residual_diagnostics(model.encoder.encode(training.observations), quadratic)
        result['covariance_estimation_seconds'] = perf_counter()-clock
        V.setflags(write=False)
        result['innovation_covariance'] = V.tolist()
        assert parameter_hash(mean_parameters(model, quadratic)) == frozen_hash
        result['mean_parameters_unchanged_after_covariance'] = True
        _, result['training_prediction_diagnostics'] = predict(training.observations, model, quadratic, V)
        validation = generate_histories(75, 100, seed=126)
        clock = perf_counter()
        result['validation'], _ = evaluate(validation, model, quadratic, V)
        result['validation_seconds'] = perf_counter()-clock
        result['validation_persisted_before_test'] = True
        save()
        print(json.dumps({'parameter_parity': result['parameter_parity'], 'validation_decisions': result['validation']['decisions']}, indent=2), flush=True)
        result['test_root_status'] = '129 inspected; one generation/evaluation; later reuse is benchmark only'
        save()
        test = generate_histories(75, 100, seed=129)
        clock = perf_counter()
        result['test'], errors = evaluate(test, model, quadratic, V)
        result['test_seconds'] = perf_counter()-clock
        save()
        all_finite = all(d['all_forecasts_finite'] for d in (result['training_prediction_diagnostics'],
            result['validation']['prediction_diagnostics'], result['test']['prediction_diagnostics']))
        result['decisions'] = report_decisions(result['test'], all_finite)
        clock = perf_counter()
        if all_finite and all(12 in errors[k] for k in ('gaussian_closure', 'quadratic_point')):
            result['h12_conditional_bootstrap'] = paired_bootstrap(errors['gaussian_closure'][12], errors['quadratic_point'][12])
        else:
            result['h12_conditional_bootstrap'] = {'available': False, 'reason': 'failed contrast; no replacement'}
        result['bootstrap_seconds'] = perf_counter()-clock
        assert parameter_hash(mean_parameters(model, quadratic)) == frozen_hash
        result['mean_parameters_unchanged_after_evaluation'] = True
        result['status'] = 'complete; all outcomes including failures retained; no tuning or rerun'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'decisions': result['decisions'], 'bootstrap': result['h12_conditional_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
            decisions=decisions([None]*3, [None]*3, [None]*3, False), elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

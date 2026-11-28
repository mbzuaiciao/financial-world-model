"""EXP-009: fixed threshold world, shared representation/readout, one fresh test."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model.baselines import HORIZONS, ORIGINS, causal_windows, fit_affine_ols
from financial_world_model.coupled_world import coupled_filter, conditional_response as coupled_response
from financial_world_model.latent_dynamics import spectrum
from financial_world_model.sample_efficiency import fit_budget, fit_probes, require_finite_arrays
from financial_world_model.simulator import C, H, Q, R
from financial_world_model.threshold_world import (
    BURN_IN, QuadraticTransition, conditional_response, conditional_states,
    gaussian_hinge_mean, generate_histories, paired_bootstrap, primary_gate,
    quadratic_features, rollout_forecast,
)
from run_baselines import CHANNELS, discrimination, state_metrics
from run_sample_efficiency import affine_record, fitted_record

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-009-results.json'


def fit_quadratic_raw(observations):
    x = quadratic_features(causal_windows(observations).reshape(-1, 12))
    fits = {h: fit_affine_ols(x, observations[:, ORIGINS+h].reshape(-1, 3)) for h in HORIZONS}
    require_finite_arrays(*(a for f in fits.values() for a in vars(f).values()))
    return fits


def predict(observations, model, quadratic, raw):
    """No labels/truth arguments; references use only their stipulated linear law."""
    z = model.encoder.encode(observations)
    windows = causal_windows(observations)
    x = windows.reshape(*z.shape[:2], 12)
    qx = quadratic_features(x)
    filtered, covariance = coupled_filter(windows)
    predictions = {k: {} for k in ('recursive', 'quadratic_recursive', 'rrr_direct', 'linear_ols',
                                    'quadratic_raw_ols', 'persistence', 'kalman_coupled_misspecified')}
    rollout = {k: {} for k in ('recursive', 'quadratic_recursive')}
    for h in HORIZONS:
        for key, step in (('recursive', lambda current: model.dynamics.rollout(current, 1)),
                          ('quadratic_recursive', quadratic.step)):
            predictions[key][h], rollout[key][str(h)] = rollout_forecast(z, h, step, model.dynamics.G, model.dynamics.d)
        predictions['rrr_direct'][h] = model.direct[h].predict(z)
        predictions['linear_ols'][h] = model.raw[h].predict(x)
        predictions['quadratic_raw_ols'][h] = raw[h].predict(qx)
        predictions['persistence'][h] = windows[:, :, -1]
        predictions['kalman_coupled_misspecified'][h] = coupled_response(filtered, h)
    finite = {name: {str(h): bool(p is not None and np.isfinite(p).all()) for h, p in forecasts.items()}
              for name, forecasts in predictions.items()}
    parity = all(finite[k]['1'] for k in ('recursive', 'quadratic_recursive', 'rrr_direct'))
    if parity:
        np.testing.assert_array_equal(predictions['recursive'][1], predictions['quadratic_recursive'][1])
        np.testing.assert_allclose(predictions['recursive'][1], predictions['rrr_direct'][1], atol=1e-12, rtol=1e-13)
    return predictions, {'finite_forecasts': finite, 'all_forecasts_finite': all(all(v.values()) for v in finite.values()),
                         'rollout': rollout, 'h1_parity': parity,
                         'misspecified_kalman_posterior_covariance': covariance.tolist()}, filtered


def error_metrics(error):
    """Scale before squaring: finite large errors need not overflow sample MSE."""
    error = np.asarray(error)
    scale = float(np.max(np.abs(error)))
    return {'mae': scale*float(np.mean(np.abs(error/scale))) if scale else 0.,
            'rmse': scale*float(np.sqrt(np.mean((error/scale)**2))) if scale else 0.}


def subset_metrics(realized, conditional, mask):
    count = int(mask.sum())
    if not count:
        return {'available': False, 'count': 0}
    return {'available': True, 'count': count, 'realized_bp': error_metrics(realized[mask]),
            'conditional_bp': error_metrics(conditional[mask])}


def evaluate(histories, model, quadratic, raw, probes):
    predictions, diagnostics, filtered = predict(histories.observations, model, quadratic, raw)
    truth = histories.evaluation_only_states[:, ORIGINS]  # AFTER all predictions exist.
    masks = {'liquidity_ge_1': truth[..., 1] >= 1, 'liquidity_lt_1': truth[..., 1] < 1}
    report, errors = {'prediction_diagnostics': diagnostics, 'forecast': {}, 'conditional_spread_rmse_bp': {}}, {}
    targets = {h: conditional_response(truth, h)[..., 0] for h in HORIZONS}
    for key, forecasts in predictions.items():
        report['forecast'][key], report['conditional_spread_rmse_bp'][key], errors[key] = {}, {}, {}
        for h, prediction in forecasts.items():
            if not diagnostics['finite_forecasts'][key][str(h)]:
                report['forecast'][key][str(h)] = {'available': False, 'reason': 'nonfinite forecast; no replacement'}
                report['conditional_spread_rmse_bp'][key][str(h)] = None
                continue
            realized = prediction-histories.observations[:, ORIGINS+h]
            conditional = prediction[..., 0]-targets[h]
            errors[key][h] = conditional
            report['conditional_spread_rmse_bp'][key][str(h)] = error_metrics(conditional)['rmse']
            report['forecast'][key][str(h)] = {
                'available': True,
                'realized_channels': {c: error_metrics(realized[..., j]) for j, c in enumerate(CHANNELS)},
                'spread_by_liquidity': {name: subset_metrics(realized[..., 0], conditional, mask) for name, mask in masks.items()}}
    z = model.encoder.encode(histories.observations)
    estimates = {'rrr_supervised_probe': probes['rrr'].predict(z),
                 'raw_supervised_probe': probes['raw'].predict(causal_windows(histories.observations).reshape(*z.shape[:2], 12)),
                 'kalman_coupled_misspecified': filtered}
    report['state_inference'] = {k: state_metrics(v, truth) for k, v in estimates.items()}
    report['relative_state_discrimination'] = {k: discrimination(v, truth) for k, v in estimates.items()}
    conditional = report['conditional_spread_rmse_bp']
    report['conditional_ratios_to_affine'] = {k: {h: value/conditional['recursive'][h]
        if value is not None and conditional['recursive'][h] not in (None, 0) else None
        for h, value in values.items()} for k, values in conditional.items()}
    report['primary_gate'] = primary_gate([conditional['recursive'][str(h)] for h in HORIZONS],
        [conditional['quadratic_recursive'][str(h)] for h in HORIZONS], diagnostics['all_forecasts_finite'])
    json.dumps(report, allow_nan=False)
    return report, errors


def shared_parameter_hash(model):
    values = {k: v.tolist() for k, v in vars(model.encoder).items()}
    values.update(G=model.dynamics.G.tolist(), d=model.dynamics.d.tolist())
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-009 including partial/failed runs; root127 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-009 code/protocol before scientific execution.')
    started = perf_counter()
    paths = sorted([str(p.relative_to(ROOT)) for folder in ('src', 'scripts', 'tests') for p in (ROOT/folder).rglob('*.py')]
                   +['AGENTS.md', 'docs/exp-009.md', 'docs/research-synthesis.md', 'docs/mathematical-foundations.md',
                     'docs/exp-008.md', 'docs/exp-008-results.json', 'pyproject.toml', 'uv.lock'])
    result = {'experiment': 'EXP-009', 'status': 'started; no replacement run',
              'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': version('torch'),
                              'pytest': version('pytest'), 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_threshold_world.py',
              'protocol': {'train': [125, 350], 'validation': [126, 75], 'test': [127, 75], 'retained_observations': 100,
                           'burn_in_transitions': BURN_IN, 'origins_inclusive': [3, 87], 'transition_origins_inclusive': [3, 86],
                           'horizons': [1, 4, 12], 'rank': 2, 'rrr_target_weeks': 4, 'quadratic_latent_feature_order': ['z1', 'z2', 'z1^2', 'z1*z2', 'z2^2'],
                           'quadratic_raw_feature_order': '12 oldest-first native window coordinates, then products i<=j lexicographic; 90 features',
                           'h12_reduction_threshold': .05, 'h4_ratio_tolerance': 1.05, 'stress_subset': 'true l>=1 evaluation only',
                           'bootstrap_root': 128, 'bootstrap_draws': 2000},
              'world': {'fundamental_persistence': .95, 'liquidity_persistence': .50, 'linear_coupling': .20,
                        'hinge_coefficient': .30, 'hinge_threshold': 1., 'Q': Q.tolist(), 'H': H.tolist(), 'R': R.tolist(), 'c': C.tolist(),
                        'initial_before_burn': 'f=0; l=one standard-normal scalar; then400 process draws of length2; no measurements',
                        'initial_f_attenuation': .95**400, 'stationary_f_mean': float(.30*gaussian_hinge_mean(0., 1.)/(1-.95)),
                        'stationary_state_is_gaussian': False, 'finite_burn_in_is_exact_stationary': False,
                        'exact_conditional_paths': {str(h): {'states': conditional_states([[0, 1], [0, 2]], h).tolist(),
                                                           'observations': conditional_response([[0, 1], [0, 2]], h).tolist()} for h in (0, 1, 4, 12)}},
              'test_root_status': '127 not generated'}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    try:
        training = generate_histories(350, 100, seed=125)
        clock = perf_counter()
        model = fit_budget(training.observations)
        result['affine_rrr_fit_seconds'] = perf_counter()-clock
        shared_hash = shared_parameter_hash(model)
        clock = perf_counter()
        quadratic = QuadraticTransition.fit(model.encoder.encode(training.observations))
        result['quadratic_latent_fit_seconds'] = perf_counter()-clock
        clock = perf_counter()
        raw = fit_quadratic_raw(training.observations)
        result['quadratic_raw_fits_seconds'] = perf_counter()-clock
        clock = perf_counter()
        probes = fit_probes(model, training.observations, training.evaluation_only_states)
        result['probe_fit_seconds'] = perf_counter()-clock
        result['parameters'] = fitted_record(model, probes)
        result['parameters']['quadratic_transition'] = {k: v.tolist() for k, v in vars(quadratic).items()}
        result['parameters']['quadratic_raw_readouts'] = {str(h): affine_record(f) for h, f in raw.items()}
        result['shared_encoder_readout_sha256'] = shared_hash
        assert shared_parameter_hash(model) == shared_hash
        result['shared_encoder_readout_unchanged_after_fits'] = True
        result['affine_spectrum'] = spectrum(model.dynamics.F)
        _, result['training_prediction_diagnostics'], _ = predict(training.observations, model, quadratic, raw)
        save()
        validation = generate_histories(75, 100, seed=126)
        clock = perf_counter()
        result['validation'], _ = evaluate(validation, model, quadratic, raw, probes)
        result['validation_seconds'] = perf_counter()-clock
        result['validation_persisted_before_test'] = True
        save()
        print(json.dumps({'validation_gate': result['validation']['primary_gate']}, indent=2), flush=True)
        result['test_root_status'] = '127 inspected; one generation/evaluation; later reuse is benchmark only'
        save()
        test = generate_histories(75, 100, seed=127)
        clock = perf_counter()
        result['test'], errors = evaluate(test, model, quadratic, raw, probes)
        result['test_seconds'] = perf_counter()-clock
        save()
        all_finite = all(d['all_forecasts_finite'] for d in (result['training_prediction_diagnostics'],
            result['validation']['prediction_diagnostics'], result['test']['prediction_diagnostics']))
        conditional = result['test']['conditional_spread_rmse_bp']
        result['primary_gate'] = primary_gate([conditional['recursive'][str(h)] for h in HORIZONS],
            [conditional['quadratic_recursive'][str(h)] for h in HORIZONS], all_finite)
        clock = perf_counter()
        if all(h in errors[k] for k in ('recursive', 'quadratic_recursive') for h in HORIZONS):
            result['h12_conditional_bootstrap'] = paired_bootstrap(errors['quadratic_recursive'][12], errors['recursive'][12])
        else:
            result['h12_conditional_bootstrap'] = {'available': False, 'reason': 'failed contrast; no replacement'}
        result['bootstrap_seconds'] = perf_counter()-clock
        assert shared_parameter_hash(model) == shared_hash
        result['shared_encoder_readout_unchanged_after_evaluation'] = True
        result['status'] = 'complete; all outcomes including failures retained; no tuning or rerun'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'primary_gate': result['primary_gate'], 'bootstrap': result['h12_conditional_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
                      primary_gate={'available': False, 'passed': False}, elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

"""Fixed EXP-004; commit code/protocol first. No retraining or silent reruns."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from financial_world_model.baselines import HORIZONS, ORIGINS, fit_affine_ols, fit_linear_forecasters, predict_forecasters
from financial_world_model.latent_dynamics import FrozenRRR, LatentDynamics, decision, native_affine, paired_bootstrap, residual_diagnostics, spectrum
from financial_world_model.simulator import A, C, H, generate_histories
from run_baselines import CHANNELS, error_metrics

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-004-results.json'
SOURCE = ROOT/'docs/exp-003-results.json'


def evaluate(histories, encoder, model, direct, raw):
    y = histories.observations
    z = encoder.encode(y)
    predictions, _, _ = predict_forecasters(y, raw)
    predictions['rrr_direct'] = {h: direct[h].predict(z) for h in HORIZONS}
    predictions['recursive'] = {h: model.forecast(z, h) for h in HORIZONS}
    np.testing.assert_allclose(predictions['recursive'][1], predictions['rrr_direct'][1], rtol=1e-13, atol=1e-12)
    # Hidden labels/parameters enter only AFTER observation-only predictions.
    truth = histories.evaluation_only_states[:, ORIGINS]
    regimes = {'fundamental_dominant': truth[..., 0]-truth[..., 1] >= .5,
               'liquidity_dominant': truth[..., 1]-truth[..., 0] >= .5}
    report = {'histories': len(y), 'origins_per_history': len(ORIGINS), 'forecast': {},
              'conditional_spread_response_rmse_bp': {}, 'h1_equals_direct': True,
              'latent_residuals': residual_diagnostics(z, model), 'latent_rollout_rmse_per_coordinate': {}}
    conditional_errors = {}
    for name, forecasts in predictions.items():
        report['forecast'][name], report['conditional_spread_response_rmse_bp'][name] = {}, {}
        conditional_errors[name] = {}
        for h, prediction in forecasts.items():
            errors = prediction-y[:, ORIGINS+h]
            report['forecast'][name][str(h)] = {
                'channels': {c: error_metrics(errors[..., i]) for i, c in enumerate(CHANNELS)},
                'spread_by_regime': {r: {'count': int(mask.sum()), **error_metrics(errors[..., 0][mask])}
                                     for r, mask in regimes.items()}}
            target = C[0]+truth @ (H[0] @ np.linalg.matrix_power(A, h))
            conditional_errors[name][h] = prediction[..., 0]-target
            report['conditional_spread_response_rmse_bp'][name][str(h)] = error_metrics(conditional_errors[name][h])['rmse']
    for h in HORIZONS:
        # Evaluation-only future windows, never passed to forecast/rollout as inputs.
        error = model.rollout(z, h)-encoder.encode(y, ORIGINS+h)
        report['latent_rollout_rmse_per_coordinate'][str(h)] = np.sqrt(np.mean(error**2, axis=(0, 1))).tolist()
    conditional = report['conditional_spread_response_rmse_bp']
    report['conditional_recursive_to_direct_ratios'] = {str(h): conditional['recursive'][str(h)]/conditional['rrr_direct'][str(h)] for h in HORIZONS}
    report['realized_rmse_ratios_per_channel'] = {
        ref: {str(h): {c: report['forecast']['recursive'][str(h)]['channels'][c]['rmse']/report['forecast'][ref][str(h)]['channels'][c]['rmse']
                      for c in CHANNELS} for h in HORIZONS} for ref in ('rrr_direct', 'linear_ols')}
    return report, conditional_errors


def run():
    if RESULT.exists():
        raise SystemExit('Refusing overwrite: EXP-004 may already have inspected 110.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-004 code/protocol before execution.')
    started = perf_counter()
    result = {'experiment': 'EXP-004', 'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_record_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'source_record_git_blob': subprocess.check_output(['git', 'rev-parse', 'HEAD:docs/exp-003-results.json'], cwd=ROOT, text=True).strip(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_latent_dynamics.py',
              'protocol': {'roots': {'train': 101, 'validation': 102, 'test': 110}, 'histories': [350, 75, 75],
                           'observations': 100, 'origins_inclusive': [3, 87], 'transition_pair_origins_inclusive': [3, 86],
                           'horizons': [1, 4, 12], 'bootstrap_root': 111, 'bootstrap_draws': 2000,
                           'primary': 'spectral radius <1 AND conditional recursive/direct RMSE <=1.25 at h=4 AND h=12',
                           'fitting': 'one affine transition; one predictive readout reused as direct h1; direct h4/h12; raw OLS per horizon; lstsq rcond=None; no tuning'},
              'test_root_status': '110 not generated; inspected 103/107/108 excluded'}
    # Exclusive creation reserves this run even if fitting fails.
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    try:
        train = generate_histories(350, 100, seed=101)
        record = json.loads(SOURCE.read_text())
        encoder = FrozenRRR.from_record(record, train.observations)
        z = encoder.encode(train.observations)
        fit_started = perf_counter()
        model, readout = LatentDynamics.fit(z, train.observations)
        direct = {1: readout, **{h: fit_affine_ols(z.reshape(-1, 2), train.observations[:, ORIGINS+h].reshape(-1, 3)) for h in (4, 12)}}
        raw = fit_linear_forecasters(train.observations)
        result['fit_seconds'] = perf_counter()-fit_started
        result['frozen_encoder'] = {key: value.tolist() for key, value in vars(encoder).items()}
        result['encoder_verification'] = {'dimensions_scaler_train_center_and_sd_verified': True, 'oldest_first_exp003_convention': True, 'rrr_refits': 0, 'jepa_loads_or_training': 0}
        result['parameters'] = {key: value.tolist() for key, value in vars(model).items()}
        result['reference_parameters'] = {name: {str(h): {'matrix': native_affine(f)[0].tolist(), 'intercept': native_affine(f)[1].tolist()} for h, f in fits.items()} for name, fits in [('rrr_direct', direct), ('linear_ols', raw)]}
        result['spectrum'] = spectrum(model.F)
        result['validation'], _ = evaluate(generate_histories(75, 100, seed=102), encoder, model, direct, raw)
        result['all_choices_frozen_before_test'] = True
        save()
        print('Validation persisted before generating 110.', flush=True)
        result['test_root_status'] = '110 inspected; single evaluation; later reuse is benchmark only'
        save()
        result['test'], errors = evaluate(generate_histories(75, 100, seed=110), encoder, model, direct, raw)
        result['bootstrap_12w_conditional_relative_excess'] = paired_bootstrap(errors['recursive'][12], errors['rrr_direct'][12])
        result['decision'] = decision(result['spectrum'], result['test']['conditional_recursive_to_direct_ratios'])
        result['status'] = 'complete; retained regardless of outcome; no refit or tuning'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({k: result[k] for k in ('spectrum', 'decision', 'bootstrap_12w_conditional_relative_excess')}, indent=2))
    except Exception as error:
        result['status'], result['failure'] = 'failed; retained without rerun', repr(error)
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        raise


if __name__ == '__main__':
    run()

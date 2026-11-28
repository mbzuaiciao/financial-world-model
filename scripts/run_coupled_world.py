"""EXP-008: one fixed full-budget observation-only fit, one fresh evaluation."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from financial_world_model.baselines import HORIZONS, ORIGINS, causal_windows, kalman_filter, kalman_forecast
from financial_world_model.coupled_world import (
    A, align_dynamics, conditional_response, coupled_filter, forecast_gate,
    generate_histories, paired_bootstrap, stationary_covariance,
)
from financial_world_model.latent_dynamics import residual_diagnostics, spectrum
from financial_world_model.sample_efficiency import fit_budget, fit_probes, require_finite_arrays
from financial_world_model.simulator import C, H, Q, R
from run_baselines import CHANNELS, discrimination, error_metrics, state_metrics
from run_sample_efficiency import fitted_record

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-008-results.json'


def evaluate(histories, model, probes):
    y = histories.observations
    predictions = model.predict(y)  # No truth, probes or true parameters enter learner.
    windows = causal_windows(y)
    correct, correct_cov = coupled_filter(windows)
    old, old_cov = kalman_filter(windows)
    predictions.update(
        persistence={h: windows[:, :, -1] for h in HORIZONS},
        kalman_coupled_known={h: conditional_response(correct, h) for h in HORIZONS},
        kalman_phase_i_misspecified={h: kalman_forecast(old, h) for h in HORIZONS})
    np.testing.assert_allclose(predictions['recursive'][1], predictions['rrr_direct'][1], rtol=1e-13, atol=1e-12)
    # All forecasts above are complete before evaluation labels are accessed.
    truth = histories.evaluation_only_states[:, ORIGINS]
    masks = {'fundamental_dominant': truth[..., 0]-truth[..., 1] >= .5,
             'liquidity_dominant': truth[..., 1]-truth[..., 0] >= .5}
    report, errors = {'forecast': {}, 'conditional_spread_rmse_bp': {}}, {}
    for name, forecasts in predictions.items():
        report['forecast'][name], report['conditional_spread_rmse_bp'][name], errors[name] = {}, {}, {}
        for h, prediction in forecasts.items():
            require_finite_arrays(prediction)
            realized = prediction-y[:, ORIGINS+h]
            conditional = prediction[..., 0]-conditional_response(truth, h)[..., 0]
            errors[name][h] = conditional
            report['conditional_spread_rmse_bp'][name][str(h)] = error_metrics(conditional)['rmse']
            report['forecast'][name][str(h)] = {
                'realized_channels': {c: error_metrics(realized[..., j]) for j, c in enumerate(CHANNELS)},
                'spread_by_dominance': {key: {'count': int(mask.sum()),
                    'realized_bp': error_metrics(realized[..., 0][mask]),
                    'conditional_bp': error_metrics(conditional[mask])} for key, mask in masks.items()}}
    z = model.encoder.encode(y)
    estimates = {'rrr_supervised_probe': probes['rrr'].predict(z),
                 'raw_supervised_probe': probes['raw'].predict(windows.reshape(*z.shape[:2], 12)),
                 'kalman_coupled_known': correct, 'kalman_phase_i_misspecified': old}
    report['state_inference'] = {k: state_metrics(v, truth) for k, v in estimates.items()}
    report['relative_state_discrimination'] = {k: discrimination(v, truth) for k, v in estimates.items()}
    report['latent_residuals'] = residual_diagnostics(z, model.dynamics)
    report['kalman_posterior_covariances'] = {'correct': correct_cov.tolist(), 'misspecified': old_cov.tolist()}
    conditional = report['conditional_spread_rmse_bp']
    report['conditional_ratios_to_correct_kalman'] = {k: {h: v[h]/conditional['kalman_coupled_known'][h] for h in v} for k, v in conditional.items()}
    report['recursive_to_direct_conditional_ratios'] = {h: conditional['recursive'][h]/conditional['rrr_direct'][h] for h in conditional['recursive']}
    report['forecast_gate'] = forecast_gate(model.dynamics.F, [conditional['recursive'][str(h)] for h in HORIZONS],
                                          [conditional['kalman_coupled_known'][str(h)] for h in HORIZONS])
    report['h1_recursive_direct_equal'] = True
    json.dumps(report, allow_nan=False)
    return report, errors


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-008, including failed/partial runs; root123 may be inspected.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-008 implementation/protocol before scientific execution.')
    started = perf_counter()
    sources = sorted([str(p.relative_to(ROOT)) for folder in ('src', 'scripts', 'tests')
                      for p in (ROOT/folder).rglob('*.py')]+['AGENTS.md', 'docs/exp-008.md', 'uv.lock', 'pyproject.toml',
                      'docs/research-synthesis.md', 'docs/mathematical-foundations.md'])
    S = stationary_covariance()
    result = {'experiment': 'EXP-008', 'status': 'started; no replacement run',
              'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
                              'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_coupled_world.py',
              'protocol': {'train': [121, 350], 'validation': [122, 75], 'test': [123, 75], 'weeks': 100,
                           'origins_inclusive': [3, 87], 'transition_origins_inclusive': [3, 86], 'horizons': [1, 4, 12],
                           'rank': 2, 'target_weeks': 4, 'forecast_tolerance': 1.25, 'alignment_condition_guard': 100,
                           'off_diagonal_tolerance': .05, 'bootstrap_root': 124, 'bootstrap_draws': 2000,
                           'fits': 'one existing fit_budget; train-only scaler/encoder/dynamics/readouts; separate supervised probes; no tuning'},
              'world': {'A_c': A.tolist(), 'Q': Q.tolist(), 'c': C.tolist(), 'H': H.tolist(), 'R': R.tolist(),
                        'stationary_covariance': S.tolist(), 'stationary_eigenvalues': np.linalg.eigvalsh(S).tolist(),
                        'lyapunov_max_absolute_residual': float(np.max(np.abs(S-A @ S @ A.T-Q))),
                        'state_correlation': float(S[0, 1]/np.sqrt(S[0, 0]*S[1, 1])),
                        'observation_mean': C.tolist(), 'observation_covariance': (H @ S @ H.T+R).tolist(),
                        'unit_response': {str(h): {'states': np.linalg.matrix_power(A, h).T.tolist(),
                                                 'observations': conditional_response(np.eye(2), h).tolist()} for h in (0, 1, 4, 12)}},
              'test_root_status': '123 not generated'}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    try:
        training = generate_histories(350, 100, seed=121)
        fit_started = perf_counter()
        model = fit_budget(training.observations)
        probes = fit_probes(model, training.observations, training.evaluation_only_states)
        result['fit_seconds_including_probes'] = perf_counter()-fit_started
        result['parameters'] = fitted_record(model, probes)
        result['learned_spectrum'] = spectrum(model.dynamics.F)
        result['label_assisted_alignment'] = align_dynamics(model.dynamics.F, model.dynamics.b, probes['rrr'])
        validation = generate_histories(75, 100, seed=122)
        eval_started = perf_counter()
        result['validation'], _ = evaluate(validation, model, probes)
        result['validation_seconds'] = perf_counter()-eval_started
        result['validation_persisted_before_test'] = True
        save()
        print(json.dumps({'validation_forecast_gate': result['validation']['forecast_gate'],
                          'alignment': result['label_assisted_alignment']}, indent=2), flush=True)
        result['test_root_status'] = '123 inspected; one generation/evaluation; later reuse is benchmark only'
        save()  # Conservatively mark inspected BEFORE generation, including on failure.
        test = generate_histories(75, 100, seed=123)
        eval_started = perf_counter()
        result['test'], errors = evaluate(test, model, probes)
        result['test_seconds'] = perf_counter()-eval_started
        save()
        bootstrap_started = perf_counter()
        result['h12_conditional_bootstrap'] = paired_bootstrap(errors['recursive'][12], errors['kalman_phase_i_misspecified'][12])
        result['bootstrap_seconds'] = perf_counter()-bootstrap_started
        result['status'] = 'complete; all fixed outcomes retained without tuning or reruns'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'forecast_gate': result['test']['forecast_gate'], 'bootstrap': result['h12_conditional_bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
                      forecast_gate={'passed': False, 'available': False},
                      elapsed_seconds_excluding_imports=perf_counter()-started)
        save()
        raise


if __name__ == '__main__':
    run()

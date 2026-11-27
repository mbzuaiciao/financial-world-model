"""Independent Gaussian arithmetic/toy tests; never generate fresh root 117."""
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

from financial_world_model.baselines import causal_windows
from financial_world_model.state_space import (
    FLOOR, GaussianSSM, causal_window_posterior, covariance_floor, fit_em, forecast,
    gaussian_spread_score, initialize, kalman_filter, m_step, mean_gate,
    paired_mean_bootstrap, rts_smooth, uncertainty_gate,
)


def toy_model():
    return GaussianSSM(np.array([[.7, .2], [-.1, .4]]), np.array([[1., .3], [-.2, .8], [.4, 1.]]),
                       np.array([.2, -.5, .3]), np.array([[.3, .04], [.04, .2]]),
                       np.array([[.4, .03, -.01], [.03, .3, .02], [-.01, .02, .2]]),
                       np.array([.4, -.3]), np.array([[.7, .1], [.1, .5]]))


def joint_gaussian(model, length):
    # Independent unconditional block construction, without filter/smoother helpers.
    k, p = 2, 3
    means = [np.linalg.matrix_power(model.F, t) @ model.m0 for t in range(length)]
    marginal = []
    for t in range(length):
        Ft = np.linalg.matrix_power(model.F, t)
        marginal.append(Ft @ model.P0 @ Ft.T+sum((np.linalg.matrix_power(model.F, j) @ model.Q @ np.linalg.matrix_power(model.F, j).T for j in range(t)), np.zeros((k, k))))
    covariance = np.zeros((length*k, length*k))
    for s in range(length):
        for t in range(s+1):
            block = np.linalg.matrix_power(model.F, s-t) @ marginal[t]
            covariance[s*k:(s+1)*k, t*k:(t+1)*k] = block
            covariance[t*k:(t+1)*k, s*k:(s+1)*k] = block.T
    observation_map = np.kron(np.eye(length), model.D)
    observation_mean = observation_map @ np.concatenate(means)+np.tile(model.c, length)
    observation_covariance = observation_map @ covariance @ observation_map.T+np.kron(np.eye(length), model.R)
    cross = covariance @ observation_map.T
    return np.concatenate(means), covariance, observation_mean, observation_covariance, cross


def condition(model, y):
    mx, Cx, my, Cy, cross = joint_gaussian(model, y.shape[1])
    gain = np.linalg.solve(Cy, cross.T).T
    means = mx+(y.reshape(len(y), -1)-my) @ gain.T
    return means.reshape(len(y), y.shape[1], 2), Cx-gain @ cross.T, my, Cy


def test_filter_smoother_lag_and_likelihood_against_joint_gaussian():
    model = toy_model()
    y = np.random.default_rng(601).normal(size=(2, 4, 3))
    filtered = kalman_filter(model, y)
    for t in range(4):
        mean, cov, _, _ = condition(model, y[:, :t+1])
        np.testing.assert_allclose(filtered.mean[:, t], mean[:, -1], atol=1e-12)
        np.testing.assert_allclose(filtered.covariance[t], cov[-2:, -2:], atol=1e-12)
    mean, cov, my, Cy = condition(model, y)
    smoothed, smoothed_cov, lag = rts_smooth(model, filtered)
    np.testing.assert_allclose(smoothed, mean, atol=1e-12)
    for t in range(4):
        np.testing.assert_allclose(smoothed_cov[t], cov[2*t:2*t+2, 2*t:2*t+2], atol=1e-12)
        if t < 3:
            np.testing.assert_allclose(lag[t], cov[2*t+2:2*t+4, 2*t:2*t+2], atol=1e-12)
    errors = y.reshape(2, -1)-my
    logdet = np.linalg.slogdet(Cy)[1]
    expected_ll = sum(-.5*(len(my)*np.log(2*np.pi)+logdet+e @ np.linalg.solve(Cy, e)) for e in errors)
    assert filtered.log_likelihood == pytest.approx(expected_ll, abs=1e-12)


def test_expected_m_step_against_exact_sigma_point_complete_data_regressions():
    model = toy_model()
    y = np.random.default_rng(602).normal(size=(2, 3, 3))
    mean, joint_cov, _, _ = condition(model, y)
    covariances = np.stack([joint_cov[2*t:2*t+2, 2*t:2*t+2] for t in range(3)])
    lag = np.stack([joint_cov[2*t+2:2*t+4, 2*t:2*t+2] for t in range(2)])
    actual, _ = m_step(y, mean, covariances, lag)
    # 2L equally weighted sigma points reproduce the full conditional mean/covariance exactly.
    L = 6
    offsets = np.sqrt(L)*np.linalg.cholesky(joint_cov).T
    offsets = np.concatenate((offsets, -offsets))
    paths = (mean.reshape(2, 1, L)+offsets).reshape(2*2*L, 3, 2)
    outputs = np.repeat(y, 2*L, axis=0)
    previous, following = paths[:, :-1].reshape(-1, 2), paths[:, 1:].reshape(-1, 2)
    F = np.linalg.lstsq(previous, following, rcond=None)[0].T
    residual = following-previous @ F.T
    Q = residual.T @ residual/len(residual)
    design = np.column_stack((paths.reshape(-1, 2), np.ones(paths.shape[0]*3)))
    B = np.linalg.lstsq(design, outputs.reshape(-1, 3), rcond=None)[0]
    residual = outputs.reshape(-1, 3)-design @ B
    R = residual.T @ residual/len(residual)
    initial = paths[:, 0]
    P0 = np.cov(initial, rowvar=False, ddof=0)
    expected = GaussianSSM(F, B[:-1].T, B[-1], Q, R, initial.mean(axis=0), P0)
    for key in vars(expected):
        np.testing.assert_allclose(getattr(actual, key), getattr(expected, key), rtol=1e-11, atol=1e-12)


def test_initializer_floors_and_exact_30_update_trace():
    y = np.random.default_rng(603).normal(size=(3, 6, 3))
    initial, floors = initialize(y)
    np.testing.assert_allclose(initial.D.T @ initial.D, np.eye(2), atol=1e-12)
    np.testing.assert_array_equal(initial.c, y.mean(axis=(0, 1)))
    assert all(v[np.argmax(abs(v))] > 0 for v in initial.D.T)
    states = (y-initial.c) @ initial.D
    expected = np.linalg.lstsq(states[:, :-1].reshape(-1, 2), states[:, 1:].reshape(-1, 2), rcond=None)[0].T
    np.testing.assert_array_equal(initial.F, expected)
    np.testing.assert_allclose(initial.m0, states[:, 0].mean(axis=0))
    assert floors['R']['eigenvalues_floored'] == 2
    matrix, info = covariance_floor(np.array([[-2., .1], [.3, 0.]]))
    assert np.linalg.eigvalsh(matrix).min() >= FLOOR-1e-15
    assert info['eigenvalues_floored'] >= 1
    progress = []
    model = fit_em(y, lambda trace: progress.append(trace['updates_completed']))
    assert progress == list(range(31))
    for covariance in (model.Q, model.R, model.P0):
        assert np.linalg.eigvalsh(covariance).min() >= FLOOR-1e-14
    assert list(inspect.signature(fit_em).parameters) == ['standardized_observations', 'progress']
    with pytest.raises(ValueError, match='Nonfinite'):
        initialize(y*np.nan)


def test_causal_window_boundaries_prior_reset_and_forecast_covariance():
    model = toy_model()
    y = np.random.default_rng(604).normal(size=(2, 100, 3))
    windows = causal_windows(y)
    mean, cov = causal_window_posterior(model, windows)
    direct = kalman_filter(model, y[:, :4])
    np.testing.assert_array_equal(mean[:, 0], direct.mean[:, -1])
    np.testing.assert_array_equal(cov, direct.covariance[-1])
    changed = y.copy()
    changed[:, :7] += 10000
    changed[:, 11:] -= 10000
    # Origin 10 uses exactly weeks 7..10; earlier and future changes cannot enter it.
    again, _ = causal_window_posterior(model, causal_windows(changed))
    np.testing.assert_array_equal(mean[:, 7], again[:, 7])
    for h in (1, 4, 12):
        prediction, covariance = forecast(model, mean, cov, h)
        Ft = np.linalg.matrix_power(model.F, h)
        expected_cov = Ft @ cov @ Ft.T+sum((np.linalg.matrix_power(model.F, j) @ model.Q @ np.linalg.matrix_power(model.F, j).T for j in range(h)), np.zeros((2, 2)))
        np.testing.assert_allclose(prediction, mean @ Ft.T @ model.D.T+model.c, atol=1e-12)
        np.testing.assert_allclose(covariance, model.D @ expected_cov @ model.D.T+model.R, atol=1e-12)
    with pytest.raises(ValueError):
        causal_window_posterior(model, windows[..., :3, :])


def test_interval_scoring_and_gate_boundaries():
    report = gaussian_spread_score(np.zeros(4), 4., np.array([-4., -2., 0., 2.]))
    assert report['marginal_90_coverage'] == .75
    assert report['average_width_bp'] == pytest.approx(4*1.6448536269514722)
    assert report['marginal_gaussian_nll_native_bp'] == pytest.approx(.5*(np.log(8*np.pi)+6/4))
    assert mean_gate(np.diag([.5, .95]), [.95, 1.25, 1.25], [1, 1, 1])['passed']
    assert not mean_gate(np.diag([1., .5]), [.9, 1., 1.], [1, 1, 1])['passed']
    assert not mean_gate(np.eye(2)*.9, [.95001, 1, 1], [1, 1, 1])['passed']
    assert not mean_gate(np.eye(2)*.9, [.9, 1.25001, 1], [1, 1, 1])['passed']
    assert not mean_gate(np.eye(2)*np.nan, [.9, 1, 1], [1, 1, 1])['passed']
    assert uncertainty_gate([.85, .9, .95])
    assert not uncertainty_gate([.84999, .9, .95])
    assert not uncertainty_gate([.9, np.nan, .9])
    with pytest.raises(ValueError):
        gaussian_spread_score(np.zeros(4), 0., np.zeros(4))


def test_paired_bootstrap_independent_loop():
    a, b = np.random.default_rng(605).normal(size=(2, 3, 75, 85))
    a *= np.linspace(.5, 1.5, 75)[None, :, None]
    result = paired_mean_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(118))
    values = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        values.append(np.median([1-np.sqrt(np.mean(a[root, idx]**2)/np.mean(b[root, idx]**2)) for root in range(3)]))
    np.testing.assert_allclose(result['percentile_95_interval'], np.percentile(values, [2.5, 97.5]))
    with pytest.raises(ValueError):
        paired_mean_bootstrap(a[:2], b[:2])


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_state_space', Path('scripts/run_state_space.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_scaling_parity_training_variance_and_probe_isolation(monkeypatch):
    runner = runner_module(monkeypatch)
    from financial_world_model.jepa import ChannelScaler
    from financial_world_model.sample_efficiency import fit_budget, fit_probes
    from types import SimpleNamespace
    y = np.random.default_rng(606).normal(size=(20, 100, 3))*[40, 1, 2]+[100, 0, 0]
    scaler = ChannelScaler.fit(y)
    model = toy_model()
    predictions, covariances, means = runner.native_forecasts(model, scaler, y)
    mean, cov = causal_window_posterior(model, scaler.transform(causal_windows(y)))
    normalized_mean, normalized_cov = forecast(model, mean, cov, 4)
    np.testing.assert_array_equal(predictions[4], normalized_mean*scaler.scale+scaler.mean)
    np.testing.assert_allclose(covariances[4], np.diag(scaler.scale) @ normalized_cov @ np.diag(scaler.scale))
    reference = fit_budget(y)
    labels = np.random.default_rng(607).normal(size=(20, 100, 2))
    probes = fit_probes(reference, y, labels)
    saved = runner.fitted_record(reference, probes)
    assert runner.verify_reference_parity(saved, saved)['max_absolute_difference'] == 0
    import copy
    wrong = copy.deepcopy(saved)
    wrong['dynamics']['F'][0][0] += .1
    with pytest.raises(AssertionError):
        runner.verify_reference_parity(saved, wrong)
    variances = runner.raw_training_variances(reference, y)
    x = causal_windows(y).reshape(20, 85, 12)
    for h in (1, 4, 12):
        assert variances[h] == pytest.approx(np.mean((reference.raw[h].predict(x)[..., 0]-y[:, np.arange(3, 88)+h, 0])**2))
    history = SimpleNamespace(observations=y, evaluation_only_states=labels)
    fixed = runner.fixed_references(history)
    probe = runner.fit_affine_ols(means.reshape(-1, 2), labels[:, np.arange(3, 88)].reshape(-1, 2))
    before = runner.native_forecasts(model, scaler, y)[0][1].copy()
    report, _ = runner.evaluate(history, reference, probes, variances, model, scaler, probe, fixed)
    runner.fit_affine_ols(means.reshape(-1, 2), 1000-labels[:, np.arange(3, 88)].reshape(-1, 2))
    np.testing.assert_array_equal(before, runner.native_forecasts(model, scaler, y)[0][1])
    assert report['uncertainty']['state_space']['4']['native_observation_covariance'] == covariances[4].tolist()
    known = runner.known_uncertainty(history)
    from financial_world_model.simulator import A, Q, H, R
    _, known_cov = runner.known_filter(causal_windows(y))
    assert known['1']['variance_bp_squared'] == pytest.approx((H @ (A @ known_cov @ A.T+Q) @ H.T+R)[0, 0])


@pytest.mark.parametrize('fail_one', [False, True])
def test_runner_lifecycle_progress_failures_and_overwrite(monkeypatch, tmp_path, fail_one):
    import json
    from types import SimpleNamespace
    runner = runner_module(monkeypatch)
    result_path = tmp_path/'result.json'
    monkeypatch.setattr(runner, 'RESULT', result_path)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-commit')
    seeds, fits = [], []
    def generate(n, t, *, seed):
        seeds.append(seed)
        if seed == 117:
            saved = json.loads(result_path.read_text())
            assert saved['all_fits_and_validation_persisted_before_test']
            assert 'inspected' in saved['test_root_status']
            assert len(saved['training_runs']) == 3
            assert all('validation' in r for r in saved['training_runs'].values())
        # Stub only; no simulator called and no fresh research data generated.
        return SimpleNamespace(observations=np.zeros((n, t, 3)), evaluation_only_states=np.zeros((n, t, 2)))
    monkeypatch.setattr(runner, 'generate_histories', generate)
    monkeypatch.setattr(runner, 'fixed_references', lambda h: {})
    monkeypatch.setattr(runner, 'known_uncertainty', lambda h: {})
    monkeypatch.setattr(runner, 'fit_budget', lambda y: SimpleNamespace())
    monkeypatch.setattr(runner, 'fit_probes', lambda *a: {})
    monkeypatch.setattr(runner, 'fitted_record', lambda *a: {})
    monkeypatch.setattr(runner, 'verify_reference_parity', lambda *a: {'all_parameter_blocks_agree': True})
    monkeypatch.setattr(runner, 'raw_training_variances', lambda *a: {1: 1., 4: 1., 12: 1.})
    def fit(y, progress):
        fits.append(y.shape)
        progress({'initial_parameters': toy_model().record(), 'parameters': toy_model().record(), 'updates_completed': 0, 'log_likelihood': [0.]})
        if fail_one and len(fits) == 1:
            raise np.linalg.LinAlgError('toy numerical failure')
        progress({'parameters': toy_model().record(), 'updates_completed': 30, 'log_likelihood': list(range(31))})
        return toy_model()
    monkeypatch.setattr(runner, 'fit_em', fit)
    monkeypatch.setattr(runner, 'causal_window_posterior', lambda *a: (np.zeros((20, 85, 2)), np.eye(2)))
    def evaluate(h, reference, probes, variances, model, *args):
        report = {'references': {'conditional_spread_response_rmse_bp': {'recursive': {'1': 1., '4': 1., '12': 1.}}},
                  'state_space': None if model is None else {'conditional_spread_response_rmse_bp': {'state_space': {'1': .9, '4': 1., '12': 1.}}},
                  'uncertainty': {'state_space': {str(h): {'marginal_90_coverage': .9} for h in (1, 4, 12)}}}
        return report, None if model is None else (np.ones((75, 85))*.9, np.ones((75, 85)))
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    runner.run()
    saved = json.loads(result_path.read_text())
    assert seeds == [102, 112, 113, 114, 117]
    assert fits == [(20, 100, 3)]*3
    assert saved['decisions']['primary_passing_roots'] == 3-int(fail_one)
    assert saved['decisions']['primary_mean_signal']
    assert saved['h1_conditional_bootstrap']['available'] is (not fail_one)
    if fail_one:
        assert saved['training_runs']['112']['em']['updates_completed'] == 0
        assert 'no restart' in saved['training_runs']['112']['em_fit_status']
    with pytest.raises(SystemExit, match='Refusing overwrite'):
        runner.run()
    assert seeds == [102, 112, 113, 114, 117]


def test_fixed_update_budget_retains_likelihood_decreases(monkeypatch):
    import financial_world_model.state_space as module
    model = toy_model()
    monkeypatch.setattr(module, 'initialize', lambda y: (model, {}))
    values = iter([0., 1., 0.]+list(map(float, range(2, 30))))
    monkeypatch.setattr(module, 'kalman_filter', lambda *a: module.FilterResult(None, None, None, None, next(values)))
    monkeypatch.setattr(module, 'rts_smooth', lambda *a: (None, None, None))
    monkeypatch.setattr(module, 'm_step', lambda *a: (model, {}))
    traces = []
    module.fit_em(np.zeros((2, 3, 3)), lambda trace: traces.append((trace['updates_completed'], len(trace['log_likelihood']), list(trace['decreases']))))
    assert traces[-1][0:2] == (30, 31)
    assert traces[-1][2] == [{'update': 2, 'change': -1., 'magnitude': 1.}]

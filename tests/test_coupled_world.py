"""EXP-008 verification uses toy roots/arrays only; never generates root123."""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model import simulator
from financial_world_model.baselines import fit_affine_ols
from financial_world_model.coupled_world import (
    A, align_dynamics, conditional_response, coupled_filter, forecast_gate,
    generate_histories, paired_bootstrap, stationary_covariance,
)
from financial_world_model.sample_efficiency import fit_budget, fit_probes


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_coupled_world', 'scripts/run_coupled_world.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_stationary_scalar_equations_and_observation_moments():
    # Independent scalar solution, no Kronecker or matrix Lyapunov solver.
    a, g, d = .95, .20, .50
    v = .75/(1-d*d)
    r = g*d*v/(1-a*d)
    u = (.0975+2*a*g*r+g*g*v)/(1-a*a)
    expected = np.array([[u, r], [r, v]])
    np.testing.assert_allclose(stationary_covariance(), expected, rtol=1e-14)
    assert np.linalg.eigvalsh(expected).min() > 0
    assert u > 1 and r > 0 and v == 1
    # Variance of sum and both proxies, with independent measurement errors.
    observation = simulator.H @ expected @ simulator.H.T+simulator.R
    np.testing.assert_allclose(np.diag(observation),
                               [900*(u+2*r+v)+9, u+.4*r+.04*v+.0625, .04*u+.4*r+v+.0625])


def test_unit_displacements_closed_form_cross_response_and_stability():
    for h in range(13):
        k = .20*(.95**h-.50**h)/(.95-.50)
        expected = np.array([[.95**h, 0], [k, .50**h]])
        np.testing.assert_allclose(np.linalg.matrix_power(A, h).T, expected, atol=1e-15)
        np.testing.assert_allclose(conditional_response(np.eye(2), h), simulator.C+expected @ simulator.H.T)
    np.testing.assert_array_equal(conditional_response(np.eye(2), 0)[:, 0], [130, 130])
    assert conditional_response(np.eye(2), 12)[1, 0] > 107
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(A)), [.5, .95])


def test_stream_timing_reproducibility_independence_and_original_unchanged():
    first = generate_histories(3, 5, seed=801)
    again = generate_histories(3, 5, seed=801)
    longer = generate_histories(4, 5, seed=801)
    other = generate_histories(3, 5, seed=802)
    np.testing.assert_array_equal(first.observations, again.observations)
    np.testing.assert_array_equal(first.observations, longer.observations[:3])
    assert not np.array_equal(first.observations, other.observations)
    assert not np.array_equal(first.observations[0], first.observations[1])
    # Original draw order; independent RNG reconstruction including q0 Cholesky.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(801).spawn(3)[0]))
    q = np.linalg.cholesky(stationary_covariance()) @ rng.standard_normal(2)
    for t in range(5):
        if t:
            q = np.array([.95*q[0]+.2*q[1], .5*q[1]])+np.sqrt([.0975, .75])*rng.standard_normal(2)
        y = simulator.C+simulator.H @ q+np.array([3, .25, .25])*rng.standard_normal(3)
        np.testing.assert_allclose(first.evaluation_only_states[0, t], q, atol=1e-15)
        np.testing.assert_allclose(first.observations[0, t], y, atol=1e-14)
    np.testing.assert_array_equal(simulator.A, np.diag([.95, .5]))
    # Hash already committed as part of Phase I, not a new baseline generated here.
    prior = json.loads(Path('docs/exp-005-results.json').read_text())
    key = 'src/financial_world_model/simulator.py'
    assert hashlib.sha256(Path(key).read_bytes()).hexdigest() == prior['source_sha256'][key]
    with pytest.raises(TypeError):
        generate_histories(True, 5, seed=801)
    with pytest.raises(ValueError):
        generate_histories(3, 0, seed=801)


def test_coupled_filter_matches_independent_full_joint_gaussian_conditioning():
    # Construct covariance of all four state vectors through independent noise loadings.
    S = stationary_covariance()
    loading = np.zeros((8, 8))
    noise = np.zeros((8, 8))
    noise[:2, :2] = S
    for t in range(4):
        loading[2*t:2*t+2, :2] = np.linalg.matrix_power(A, t)
        for j in range(1, t+1):
            loading[2*t:2*t+2, 2*j:2*j+2] = np.linalg.matrix_power(A, t-j)
        if t:
            noise[2*t:2*t+2, 2*t:2*t+2] = simulator.Q
    joint = loading @ noise @ loading.T
    measurement = np.kron(np.eye(4), simulator.H)
    observed_cov = measurement @ joint @ measurement.T+np.kron(np.eye(4), simulator.R)
    cross = joint[-2:] @ measurement.T
    gain = np.linalg.solve(observed_cov, cross.T).T
    windows = np.random.default_rng(803).normal(size=(2, 3, 4, 3))+simulator.C
    expected_mean = (windows-simulator.C).reshape(2, 3, 12) @ gain.T
    expected_cov = joint[-2:, -2:]-gain @ cross.T
    mean, cov = coupled_filter(windows)
    np.testing.assert_allclose(mean, expected_mean, atol=1e-13)
    np.testing.assert_allclose(cov, expected_cov, atol=1e-14)


def test_label_assisted_alignment_known_affine_transform_and_guard():
    rng = np.random.default_rng(804)
    z = rng.normal(size=(500, 2))
    B, a = np.array([[2., .3], [-.1, .7]]), np.array([.1, -.2])
    probe = fit_affine_ols(z, z @ B.T+a)
    F = np.linalg.solve(B, A @ B)
    b = np.linalg.solve(B, A @ a-a)
    record = align_dynamics(F, b, probe)
    assert record['passed'] and record['available']
    np.testing.assert_allclose(record['matrix'], A, atol=1e-15)
    np.testing.assert_allclose(record['intercept'], 0, atol=1e-15)
    assert not align_dynamics(F, b, fit_affine_ols(z, np.zeros_like(z)))['available']
    ill = fit_affine_ols(z, z @ np.diag([101., 1.]))
    assert not align_dynamics(F, b, ill)['passed']
    for g, reverse, passed in ((.15, .05, True), (.25, -.05, True), (.1499, 0, False), (.2, .0501, False)):
        identity = SimpleNamespace(mean=np.zeros(2), scale=np.ones(2), coefficients=np.vstack([np.eye(2), np.zeros(2)]))
        assert align_dynamics(np.array([[.95, g], [reverse, .5]]), np.zeros(2), identity)['passed'] == passed


def test_no_future_or_label_leakage_and_independent_metric_check(monkeypatch):
    runner = runner_module(monkeypatch)
    y = np.random.default_rng(805).normal(size=(5, 100, 3))+simulator.C
    labels = np.random.default_rng(806).normal(size=(5, 100, 2))
    assert list(inspect.signature(fit_budget).parameters) == ['observations']
    model = fit_budget(y)
    predictions = model.predict(y)
    probes = fit_probes(model, y, labels)
    other = fit_probes(model, y, labels+100)
    assert not np.allclose(probes['rrr'].coefficients, other['rrr'].coefficients)
    for name, forecasts in predictions.items():
        for h, forecast in forecasts.items():
            np.testing.assert_array_equal(forecast, model.predict(y)[name][h])
    changed = y.copy()
    changed[:, 4:] += 10000
    z = model.encoder.encode(y, np.array([3]))
    np.testing.assert_array_equal(z, model.encoder.encode(changed, np.array([3])))
    for h in (1, 4, 12):
        np.testing.assert_array_equal(model.dynamics.forecast(z, h), model.dynamics.forecast(model.encoder.encode(changed, np.array([3])), h))
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, probes)
    from financial_world_model.baselines import ORIGINS
    for h in (1, 4, 12):
        truth = labels[:, ORIGINS]
        p = .95**h*truth[..., 0]+.2*(.95**h-.5**h)/.45*truth[..., 1]
        expected = predictions['recursive'][h][..., 0]-(100+30*(p+.5**h*truth[..., 1]))
        np.testing.assert_allclose(errors['recursive'][h], expected, atol=1e-13)
        assert report['conditional_spread_rmse_bp']['recursive'][str(h)] == pytest.approx(np.sqrt(np.mean(expected**2)))
        realized = predictions['recursive'][h]-y[:, ORIGINS+h]
        for j, channel in enumerate(runner.CHANNELS):
            assert report['forecast']['recursive'][str(h)]['realized_channels'][channel]['mae'] == pytest.approx(np.mean(abs(realized[..., j])))
    assert report['h1_recursive_direct_equal']


def test_gate_boundaries_and_only_prescribed_history_bootstrap():
    assert forecast_gate(A, [1.25]*3, [1.]*3)['passed']
    for i in range(3):
        errors = np.ones(3)
        errors[i] = 1.25001
        assert not forecast_gate(A, errors, [1.]*3)['passed']
    assert not forecast_gate(np.eye(2), [1.]*3, [1.]*3)['passed']
    rng = np.random.default_rng(807)
    a, b = rng.normal(size=(2, 75, 85))
    a *= np.linspace(.5, 2, 75)[:, None]
    record = paired_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(124))
    values = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        values.append(1-np.sqrt(np.mean(a[idx]**2))/np.sqrt(np.mean(b[idx]**2)))
    np.testing.assert_allclose(record['percentile_95_interval'], np.quantile(values, [.025, .975]), atol=1e-15)
    assert paired_bootstrap(a, a)['percentile_95_interval'] == [0, 0]
    with pytest.raises(ValueError):
        paired_bootstrap(a[:3], b[:3])


@pytest.mark.parametrize('fail', [None, 'validation', 'test'])
def test_runner_freeze_persist_inspected_overwrite_and_failure_retention(monkeypatch, tmp_path, fail):
    runner = runner_module(monkeypatch)
    result = tmp_path/'result.json'
    monkeypatch.setattr(runner, 'RESULT', result)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze')
    events = []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed == 123:
            saved = json.loads(result.read_text())
            assert saved['validation_persisted_before_test']
            assert saved['validation'] == {'toy': True, 'forecast_gate': {'passed': False}}
            assert 'inspected' in saved['test_root_status']
        return SimpleNamespace(observations=np.zeros((n, t, 3)), evaluation_only_states=np.zeros((n, t, 2)))
    monkeypatch.setattr(runner, 'generate_histories', generate)  # No real generation of 123.
    calls = []
    model = SimpleNamespace(dynamics=SimpleNamespace(F=A, b=np.zeros(2)))
    def fit(y):
        calls.append(len(y))
        return model
    monkeypatch.setattr(runner, 'fit_budget', fit)
    monkeypatch.setattr(runner, 'fit_probes', lambda *args: {'rrr': None})
    monkeypatch.setattr(runner, 'fitted_record', lambda *args: {'toy': True})
    monkeypatch.setattr(runner, 'align_dynamics', lambda *args: {'passed': False})
    def evaluate(*args):
        if (fail == 'validation' and len(events) == 2) or (fail == 'test' and len(events) == 3):
            raise ValueError('toy retained failure')
        return {'toy': True, 'forecast_gate': {'passed': False}}, {k: {12: np.ones((75, 85))} for k in ('recursive', 'kalman_phase_i_misspecified')}
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    if fail:
        with pytest.raises(ValueError, match='retained failure'):
            runner.run()
        assert json.loads(result.read_text())['status'] == 'failed; retained without rerun'
    else:
        runner.run()
        assert json.loads(result.read_text())['status'].startswith('complete')
    assert events == ([121, 122] if fail == 'validation' else [121, 122, 123])
    assert calls == [350]
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        runner.run()

"""EXP-009 toy verification; no test generates fresh research root127."""
import hashlib
import importlib.util
import inspect
import json
from math import erfc, exp, pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.baselines import ORIGINS, causal_windows
from financial_world_model.latent_dynamics import adjacent_pairs
from financial_world_model.sample_efficiency import fit_budget, fit_probes
from financial_world_model.simulator import C, H
from financial_world_model.threshold_world import (
    BURN_IN, QuadraticTransition, conditional_response, conditional_states,
    gaussian_hinge_mean, generate_histories, mean_step, paired_bootstrap,
    primary_gate, quadratic_features, rollout_forecast,
)


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_threshold_world', 'scripts/run_threshold_world.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_hinge_against_independent_quadrature_and_special_cases():
    nodes, weights = np.polynomial.legendre.leggauss(160)
    for mu, sd in ((-2., 1.), (0., 1.), (1., 2.), (2., .5)):
        # Direct x-domain density integration over [1, mu+12sigma], no CDF.
        end = mu+12*sd
        x = 1+(nodes+1)*(end-1)/2
        integrand = (x-1)*np.exp(-.5*((x-mu)/sd)**2)/(sd*sqrt(2*pi))
        expected = (end-1)/2*(weights @ integrand)
        assert float(gaussian_hinge_mean(mu, sd)) == pytest.approx(expected, abs=1e-13)
    np.testing.assert_array_equal(gaussian_hinge_mean([-2, 1, 2], 0), [0, 0, 1])
    assert gaussian_hinge_mean(1., 2.) == pytest.approx(2/sqrt(2*pi))
    expected = exp(-.5)/sqrt(2*pi)-.5*erfc(1/sqrt(2))
    assert gaussian_hinge_mean(0., 1.) == pytest.approx(expected)
    assert .3*expected/.05 == pytest.approx(.4998928235261178)
    with pytest.raises(ValueError):
        gaussian_hinge_mean(0, -1)


def test_conditional_recursion_matches_independent_sum_and_is_not_noise_free():
    states = np.array([[0., 1.], [0., 2.], [1.4, -.8]])
    for h in (0, 1, 4, 12):
        expected = []
        for f, l in states:
            accumulated = .95**h*f
            for j in range(h):
                mu, sd = .5**j*l, sqrt(1-.5**(2*j))
                if j == 0:
                    hinge = max(l-1, 0)
                else:
                    alpha = (mu-1)/sd
                    hinge = (mu-1)*.5*erfc(-alpha/sqrt(2))+sd*exp(-alpha*alpha/2)/sqrt(2*pi)
                accumulated += .95**(h-1-j)*(.2*mu+.3*hinge)
            expected.append([accumulated, .5**h*l])
        np.testing.assert_allclose(conditional_states(states, h), expected, atol=1e-15)
        np.testing.assert_allclose(conditional_response(states, h), C+np.array(expected) @ H.T)
    deterministic = mean_step(mean_step(states))
    assert np.all(conditional_states(states, 2)[:, 0] > deterministic[:, 0])
    np.testing.assert_array_equal(conditional_states(states, 1), mean_step(states))
    with pytest.raises(ValueError):
        conditional_states(states, -1)


def test_burn_in_stream_draw_order_independent_histories_and_previous_simulators():
    assert BURN_IN == 400
    original = generate_histories(2, 5, seed=901)
    repeat = generate_histories(2, 5, seed=901)
    expanded = generate_histories(3, 5, seed=901)
    different = generate_histories(2, 5, seed=902)
    np.testing.assert_array_equal(original.observations, repeat.observations)
    np.testing.assert_array_equal(original.observations, expanded.observations[:2])
    assert not np.array_equal(original.observations, different.observations)
    assert not np.array_equal(original.observations[0], original.observations[1])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(901).spawn(2)[0]))
    f, l = 0., rng.standard_normal()
    for _ in range(400):
        ef, el = rng.standard_normal(2)
        f, l = .95*f+.2*l+.3*max(l-1, 0)+sqrt(.0975)*ef, .5*l+sqrt(.75)*el
    for t in range(5):
        if t:
            ef, el = rng.standard_normal(2)
            f, l = .95*f+.2*l+.3*max(l-1, 0)+sqrt(.0975)*ef, .5*l+sqrt(.75)*el
        y = C+H @ [f, l]+np.array([3, .25, .25])*rng.standard_normal(3)
        np.testing.assert_allclose(original.evaluation_only_states[0, t], [f, l], atol=1e-15)
        np.testing.assert_allclose(original.observations[0, t], y, atol=1e-14)
    # Same-liquidity, same-noise initial f influence decays exactly by .95^n.
    a, b = np.array([0., -.3]), np.array([2., -.3])
    for _ in range(80):
        a, b = mean_step(a), mean_step(b)
    assert b[0]-a[0] == pytest.approx(2*.95**80, abs=1e-15)
    prior = json.loads(Path('docs/exp-008-results.json').read_text())
    for key in ('src/financial_world_model/simulator.py', 'src/financial_world_model/coupled_world.py'):
        assert hashlib.sha256(Path(key).read_bytes()).hexdigest() == prior['source_sha256'][key]
    with pytest.raises(TypeError):
        generate_histories(2, 5, seed=True)
    with pytest.raises(ValueError):
        generate_histories(0, 5, seed=901)


def test_quadratic_feature_order_and_exact_toy_transition_recovery():
    np.testing.assert_array_equal(quadratic_features([[2, 3]]), [[2, 3, 4, 6, 9]])
    x = np.arange(1, 13, dtype=float)
    expected = np.array([*x, *[x[i]*x[j] for i in range(12) for j in range(i, 12)]])
    np.testing.assert_array_equal(quadratic_features(x), expected)
    assert len(expected) == 90
    rng = np.random.default_rng(903)
    initial = rng.normal(size=(300, 2))
    matrix = np.array([[.4, .2, .04, -.03, .02], [.1, .3, -.02, .01, .03]])
    intercept = [.1, -.2]
    target = quadratic_features(initial) @ matrix.T+intercept
    z = np.stack((initial, target), axis=1)
    fit = QuadraticTransition.fit(z)
    np.testing.assert_allclose(fit.matrix, matrix, atol=1e-14)
    np.testing.assert_allclose(fit.intercept, intercept, atol=1e-14)
    np.testing.assert_allclose(fit.step(initial), target, atol=1e-14)
    # Pair slicing must not link different histories.
    first, second = adjacent_pairs(z)
    np.testing.assert_array_equal(first, initial)
    np.testing.assert_array_equal(second, target)


def test_shared_readout_scaling_causality_label_isolation_and_metrics(monkeypatch):
    runner = runner_module(monkeypatch)
    y = np.random.default_rng(904).normal(size=(5, 100, 3))+C
    labels = np.random.default_rng(905).normal(size=(5, 100, 2))
    assert list(inspect.signature(fit_budget).parameters) == ['observations']
    assert list(inspect.signature(QuadraticTransition.fit).parameters) == ['z']
    model = fit_budget(y)
    shared = runner.shared_parameter_hash(model)
    quadratic = QuadraticTransition.fit(model.encoder.encode(y))
    raw = runner.fit_quadratic_raw(y)
    probes = fit_probes(model, y, labels)
    predictions, diagnostics, _ = runner.predict(y, model, quadratic, raw)
    assert diagnostics['h1_parity']
    # Existing predictor and generic rollout path agree at each horizon.
    old = model.predict(y)
    for name in ('recursive', 'rrr_direct', 'linear_ols'):
        for h in (1, 4, 12):
            np.testing.assert_allclose(predictions[name][h], old[name][h], atol=1e-12)
    changed = y.copy()
    changed[:, 4:] += 10000
    z = model.encoder.encode(y, np.array([3]))
    np.testing.assert_array_equal(z, model.encoder.encode(changed, np.array([3])))
    for h in (1, 4, 12):
        p, d = rollout_forecast(z, h, quadratic.step, model.dynamics.G, model.dynamics.d)
        other, _ = rollout_forecast(model.encoder.encode(changed, np.array([3])), h, quadratic.step, model.dynamics.G, model.dynamics.d)
        np.testing.assert_array_equal(p, other)
    features = quadratic_features(causal_windows(y).reshape(-1, 12))
    np.testing.assert_allclose(raw[4].mean, features.mean(axis=0))
    np.testing.assert_allclose(raw[4].scale, features.std(axis=0))
    # Probe labels can change with no effect on forecast parameters or output.
    other_probes = fit_probes(model, y, -labels+100)
    assert not np.allclose(probes['rrr'].coefficients, other_probes['rrr'].coefficients)
    assert runner.shared_parameter_hash(model) == shared
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, quadratic, raw, probes)
    for h in (1, 4, 12):
        expected = predictions['quadratic_recursive'][h][..., 0]-conditional_response(labels[:, ORIGINS], h)[..., 0]
        np.testing.assert_allclose(errors['quadratic_recursive'][h], expected)
        assert report['conditional_spread_rmse_bp']['quadratic_recursive'][str(h)] == pytest.approx(np.sqrt(np.mean(expected**2)))
        mask = labels[:, ORIGINS, 1] >= 1
        subset = report['forecast']['quadratic_recursive'][str(h)]['spread_by_liquidity']['liquidity_ge_1']
        assert subset['count'] == mask.sum()
        assert subset['conditional_bp']['rmse'] == pytest.approx(np.sqrt(np.mean(expected[mask]**2)))
    assert runner.subset_metrics(np.ones(3), np.ones(3), np.zeros(3, dtype=bool)) == {'available': False, 'count': 0}


def test_rollout_magnitudes_and_nonfinite_candidate_retains_other_methods(monkeypatch):
    runner = runner_module(monkeypatch)
    y = np.random.default_rng(906).normal(size=(5, 100, 3))+C
    labels = np.random.default_rng(907).normal(size=(5, 100, 2))
    model = fit_budget(y)
    quadratic = SimpleNamespace(step=lambda z: np.full_like(z, np.inf))
    raw = runner.fit_quadratic_raw(y)
    probes = fit_probes(model, y, labels)
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, quadratic, raw, probes)
    assert report['prediction_diagnostics']['h1_parity']
    assert not report['primary_gate']['passed']
    assert report['forecast']['quadratic_recursive']['12']['available'] is False
    assert report['forecast']['quadratic_raw_ols']['12']['available']
    assert 12 not in errors['quadratic_recursive'] and 12 in errors['recursive']
    assert report['prediction_diagnostics']['rollout']['quadratic_recursive']['4']['first_nonfinite_transition'] == 1
    _, diag = rollout_forecast(np.array([[2., -3.]]), 4, lambda z: -2*z, np.eye(2), np.zeros(2))
    assert diag['max_absolute_rolled_coordinate'] == 24
    with pytest.raises(ValueError):
        rollout_forecast(np.ones((2, 2)), 0, lambda z: z, np.eye(2), np.zeros(2))


def test_fixed_gate_boundaries_and_bootstrap_against_loop():
    assert primary_gate([2, 4, 10], [2, 4.2, 9.5], True)['passed']
    assert not primary_gate([2, 4, 10], [2, 4.20001, 9.5], True)['passed']
    assert not primary_gate([2, 4, 10], [2, 4.2, 9.50001], True)['passed']
    assert not primary_gate([2, 4, 10], [2, 4.2, 9.5], False)['passed']
    assert not primary_gate([2, 4, 10], [2, None, None], False)['passed']
    rng = np.random.default_rng(908)
    a, b = rng.normal(size=(2, 75, 85))
    a *= np.linspace(.3, 2, 75)[:, None]
    record = paired_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(128))
    values = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        values.append(1-np.sqrt(np.mean(a[idx]**2))/np.sqrt(np.mean(b[idx]**2)))
    np.testing.assert_allclose(record['percentile_95_interval'], np.quantile(values, [.025, .975]), atol=1e-15)
    assert paired_bootstrap(a, a)['percentile_95_interval'] == [0, 0]
    with pytest.raises(ValueError):
        paired_bootstrap(a[:2], b[:2])


@pytest.mark.parametrize('failure', [None, 'fit', 'validation', 'test', 'rollout'])
def test_runner_freeze_persist_inspected_overwrite_and_failures(monkeypatch, tmp_path, failure):
    runner = runner_module(monkeypatch)
    result = tmp_path/'record.json'
    monkeypatch.setattr(runner, 'RESULT', result)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze')
    events, fits = [], []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed == 127:
            saved = json.loads(result.read_text())
            assert saved['validation_persisted_before_test']
            assert 'validation' in saved
            assert 'inspected' in saved['test_root_status']
        return SimpleNamespace(observations=np.zeros((n, t, 3)), evaluation_only_states=np.zeros((n, t, 2)))
    monkeypatch.setattr(runner, 'generate_histories', generate)  # Stub; no fresh127 data.
    model = SimpleNamespace(dynamics=SimpleNamespace(F=np.diag([.95, .5])), encoder=SimpleNamespace(encode=lambda y: np.zeros((len(y), 85, 2))))
    def fit(y):
        fits.append('rrr')
        if failure == 'fit':
            raise ValueError('toy retained fit failure')
        return model
    monkeypatch.setattr(runner, 'fit_budget', fit)
    def quadratic_fit(z):
        fits.append('quadratic')
        return SimpleNamespace(matrix=np.zeros((2, 5)), intercept=np.zeros(2))
    monkeypatch.setattr(runner.QuadraticTransition, 'fit', quadratic_fit)
    def raw_fit(y):
        fits.append('raw')
        return {}
    monkeypatch.setattr(runner, 'fit_quadratic_raw', raw_fit)
    monkeypatch.setattr(runner, 'fit_probes', lambda *args: {})
    monkeypatch.setattr(runner, 'shared_parameter_hash', lambda *args: 'toy-hash')
    monkeypatch.setattr(runner, 'fitted_record', lambda *args: {})
    diagnostics = {'all_forecasts_finite': failure != 'rollout'}
    monkeypatch.setattr(runner, 'predict', lambda *args: ({}, diagnostics, None))
    def evaluate(*args):
        if failure == 'validation' and len(events) == 2 or failure == 'test' and len(events) == 3:
            raise ValueError('toy retained evaluation failure')
        conditional = {k: {str(h): value for h in (1, 4, 12)} for k, value in (('recursive', 1.), ('quadratic_recursive', .9))}
        errors = {k: {h: np.ones((75, 85)) for h in (1, 4, 12)} for k in conditional}
        if failure == 'rollout':
            conditional['quadratic_recursive']['12'] = None
            errors['quadratic_recursive'].pop(12)
        return {'primary_gate': {'passed': False}, 'prediction_diagnostics': diagnostics, 'conditional_spread_rmse_bp': conditional}, errors
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    if failure in ('fit', 'validation', 'test'):
        with pytest.raises(ValueError, match='retained'):
            runner.run()
        assert json.loads(result.read_text())['status'] == 'failed; retained without rerun'
    else:
        runner.run()
        record = json.loads(result.read_text())
        assert record['primary_gate']['passed'] == (failure != 'rollout')
        assert record['h12_conditional_bootstrap']['available'] == (failure != 'rollout')
    assert fits == (['rrr'] if failure == 'fit' else ['rrr', 'quadratic', 'raw'])
    assert events == ([125] if failure == 'fit' else [125, 126] if failure == 'validation' else [125, 126, 127])
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        runner.run()


def test_dirty_tree_refuses_before_any_generation(monkeypatch, tmp_path):
    runner = runner_module(monkeypatch)
    monkeypatch.setattr(runner, 'RESULT', tmp_path/'unused.json')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *args, **kw: ' M toy.py')
    monkeypatch.setattr(runner, 'generate_histories', lambda *args, **kw: pytest.fail('must not generate'))
    with pytest.raises(SystemExit, match='Commit EXP-009'):
        runner.run()

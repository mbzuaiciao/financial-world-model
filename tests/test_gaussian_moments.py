"""EXP-010 independent moment checks and toy lifecycle; never generate root129."""
import copy
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.gaussian_moments import (
    GaussianQuadratic, closure_forecast, covariance_check, decisions, paired_bootstrap, residual_diagnostics,
)
from financial_world_model.sample_efficiency import fit_budget
from financial_world_model.threshold_world import QuadraticTransition, conditional_response
from financial_world_model.baselines import ORIGINS


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_gaussian_moments', 'scripts/run_gaussian_moments.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_scalar_gaussian_moments_against_deterministic_gauss_hermite():
    nodes, weights = np.polynomial.hermite.hermgauss(5)
    m, P, V = np.array([.2]), np.array([[.4]]), np.array([[.1]])
    gaussian = GaussianQuadratic(np.array([[.7]]), np.array([[[.3]]]), np.array([1.2]))
    mean, covariance = gaussian.step(m, P, V)
    x = .2+np.sqrt(.8)*nodes
    y = 1.2+.7*x+.3*x*x
    expected_mean = weights @ y/np.sqrt(np.pi)
    expected_variance = weights @ ((y-expected_mean)**2)/np.sqrt(np.pi)+.1
    np.testing.assert_allclose(mean, [expected_mean], atol=1e-14)
    np.testing.assert_allclose(covariance, [[expected_variance]], atol=1e-14)


def test_multivariate_moments_independent_quadrature_cross_terms_and_batching():
    q = QuadraticTransition(np.array([[.8, .1, .3, -.4, .2], [-.2, .6, -.1, .5, .4]]), np.array([.2, -.3]))
    gaussian = GaussianQuadratic.from_transition(q)
    assert gaussian.B[0, 0, 1] == -.2 and gaussian.B[1, 1, 0] == .25
    means = np.array([[.5, -.2], [-.8, .7]])
    P = np.array([[.7, .25], [.25, .5]])
    V = np.array([[.2, -.03], [-.03, .1]])
    actual_m, actual_P = gaussian.step(means, np.broadcast_to(P, (2, 2, 2)), V)
    nodes, weights = np.polynomial.hermite.hermgauss(5)
    L = np.linalg.cholesky(P)
    for n, m in enumerate(means):
        ys, ws = [], []
        for i in range(5):
            for j in range(5):
                x, y = m+np.sqrt(2)*L @ [nodes[i], nodes[j]]
                # Independent feature-order polynomial, no moment implementation.
                ys.append([.2+.8*x+.1*y+.3*x*x-.4*x*y+.2*y*y,
                           -.3-.2*x+.6*y-.1*x*x+.5*x*y+.4*y*y])
                ws.append(weights[i]*weights[j]/np.pi)
        ys, ws = np.array(ys), np.array(ws)
        expected = ws @ ys
        centered = ys-expected
        covariance = centered.T @ (ws[:, None]*centered)+V
        np.testing.assert_allclose(actual_m[n], expected, atol=1e-14)
        np.testing.assert_allclose(actual_P[n], covariance, atol=1e-14)
    # Pure cross/square maps expose off-diagonal Isserlis terms.
    pure = GaussianQuadratic.from_transition(QuadraticTransition(
        np.array([[0., 0, 0, 1, 0], [0, 0, 1, 0, 0]]), np.zeros(2)))
    mean, cov = pure.step(np.zeros(2), P, np.zeros((2, 2)))
    np.testing.assert_allclose(mean, [P[0, 1], P[0, 0]])
    np.testing.assert_allclose(cov, [[P[0, 0]*P[1, 1]+P[0, 1]**2, 2*P[0, 0]*P[0, 1]],
                                     [2*P[0, 0]*P[0, 1], 2*P[0, 0]**2]])


def test_zero_covariance_parity_and_affine_special_case_h_minus_one():
    q = QuadraticTransition(np.array([[.8, .1, .2, .4, -.1], [.1, .5, .3, -.2, .1]]), np.array([.2, -.1]))
    z = np.array([[.4, -.3], [1., .7]])
    V = np.array([[.2, .04], [.04, .3]])
    mean, cov = GaussianQuadratic.from_transition(q).step(z, np.zeros((2, 2, 2)), V)
    np.testing.assert_allclose(mean, q.step(z), atol=1e-15)
    np.testing.assert_allclose(cov, np.broadcast_to(V, (2, 2, 2)))
    a, b = np.array([[.8, .1], [0., .5]]), np.array([.2, -.1])
    affine = GaussianQuadratic(a, np.zeros((2, 2, 2)), b)
    G, d = np.array([[3., 2.], [1, -.1], [0, 1]]), np.array([100., 0, 0])
    for h in (1, 4, 12):
        expected, P = z.copy(), np.zeros((2, 2))
        for _ in range(h-1):
            expected, P = expected @ a.T+b, a @ P @ a.T+V
        forecast, diag = closure_forecast(z, h, affine, V, G, d)
        np.testing.assert_allclose(forecast, expected @ G.T+d, atol=1e-13)
        assert diag['transitions'] == h-1
        assert diag['mean_final_covariance_trace'] == pytest.approx(np.trace(P))
    forecast, diag = closure_forecast(z, 1, GaussianQuadratic.from_transition(q), V, G, d)
    np.testing.assert_array_equal(forecast, z @ G.T+d)
    assert diag['max_covariance_trace'] == 0


def test_psd_roundoff_without_projection_and_invalid_nonfinite_retention():
    P = np.diag([1., -1e-15])
    checked, diag = covariance_check(P)
    assert diag['valid'] and diag['negative_eigenvalues_within_roundoff'] == 1
    np.testing.assert_array_equal(checked, P)  # No clipping of tiny negative eigenvalue.
    assert not covariance_check(np.diag([1., -1e-8]))[1]['valid']
    assert not covariance_check(np.full((2, 2), np.nan))[1]['valid']
    z = np.ones((3, 2)); G = np.eye(2); d = np.zeros(2)
    bad = SimpleNamespace(step=lambda m, P, V: (m, np.broadcast_to(np.diag([-1., 1.]), P.shape)))
    prediction, diag = closure_forecast(z, 4, bad, np.eye(2), G, d)
    assert prediction is None and not diag['valid'] and diag['failed_after_transitions'] == 1
    bad = SimpleNamespace(step=lambda m, P, V: (np.full_like(m, np.inf), P))
    prediction, diag = closure_forecast(z, 4, bad, np.eye(2), G, d)
    assert prediction is None and diag['reason'] == 'nonfinite propagated mean'
    assert closure_forecast(z, 4, bad, -np.eye(2), G, d)[0] is None
    with pytest.raises(ValueError):
        closure_forecast(z, 0, bad, np.eye(2), G, d)


def test_residual_alignment_population_centering_and_within_history_lags():
    q = QuadraticTransition(np.array([[.8, .1, .02, -.01, 0], [0, .5, 0, .01, .02]]), np.array([.1, -.2]))
    z = np.random.default_rng(1001).normal(size=(4, 85, 2))
    V, report = residual_diagnostics(z, q)
    residuals = []
    for history in z:
        rows = []
        for t in range(84):
            x, y = history[t]
            next_pred = np.array([.8*x+.1*y+.02*x*x-.01*x*y+.1, .5*y+.01*x*y+.02*y*y-.2])
            rows.append(history[t+1]-next_pred)
        residuals.append(rows)
    residuals = np.array(residuals)
    flat = residuals.reshape(-1, 2)
    np.testing.assert_allclose(report['mean'], flat.mean(axis=0))
    expected = np.zeros((2, 2))
    for row in flat:
        centered = row-flat.mean(axis=0)
        expected += np.outer(centered, centered)/len(flat)
    np.testing.assert_allclose(V, expected, atol=1e-14)
    assert report['rows'] == 4*84 and report['lag_pairs_per_history'] == 83
    for j in range(2):
        assert report['lag_one_correlations'][j] == pytest.approx(np.corrcoef(residuals[:, :-1, j].ravel(), residuals[:, 1:, j].ravel())[0, 1])
    assert list(inspect.signature(residual_diagnostics).parameters) == ['z', 'quadratic']


def test_parameter_parity_hashes_and_mutation_refusal(monkeypatch):
    runner = runner_module(monkeypatch)
    previous = json.loads(Path('docs/exp-009-results.json').read_text())['parameters']
    parameters = {k: copy.deepcopy(previous[k]) for k in ('encoder', 'rrr', 'dynamics', 'direct_readouts', 'raw_readouts', 'quadratic_transition')}
    parity = runner.verify_parameter_parity(parameters, previous)
    assert parity['all_values_bitwise_equal'] and parity['maximum_absolute_difference'] == 0
    assert parity['reproduced_sha256'] == parity['committed_subset_sha256']
    changed = copy.deepcopy(parameters)
    changed['quadratic_transition']['matrix'][0][0] += .001
    with pytest.raises(AssertionError):
        runner.verify_parameter_parity(changed, previous)
    assert runner.parameter_hash(parameters) != runner.parameter_hash(changed)
    y = np.random.default_rng(1002).normal(size=(5, 100, 3))
    model = fit_budget(y)
    q = QuadraticTransition.fit(model.encoder.encode(y))
    runner.freeze_arrays(model, q)
    with pytest.raises(ValueError, match='read-only'):
        model.dynamics.G[0, 0] = 0
    with pytest.raises(ValueError, match='read-only'):
        q.matrix[0, 0] = 0


def test_observation_only_predictions_causality_metrics_and_frozen_V(monkeypatch):
    runner = runner_module(monkeypatch)
    y = np.random.default_rng(1003).normal(size=(5, 100, 3))+[100, 0, 0]
    model = fit_budget(y)
    z = model.encoder.encode(y)
    q = QuadraticTransition.fit(z)
    V, _ = residual_diagnostics(z, q)
    original_V = V.copy()
    original_hash = runner.parameter_hash(runner.mean_parameters(model, q))
    predictions, diagnostics = runner.predict(y, model, q, V)
    assert diagnostics['h1_parity'] and diagnostics['first_latent_transition_mean_parity']
    assert list(inspect.signature(runner.predict).parameters) == ['observations', 'model', 'quadratic', 'V']
    changed = y.copy(); changed[:, 4:] += 1000
    first = model.encoder.encode(y, np.array([3]))
    second = model.encoder.encode(changed, np.array([3]))
    np.testing.assert_array_equal(first, second)
    gaussian = GaussianQuadratic.from_transition(q)
    for h in (1, 4, 12):
        a, _ = closure_forecast(first, h, gaussian, V, model.dynamics.G, model.dynamics.d)
        b, _ = closure_forecast(second, h, gaussian, V, model.dynamics.G, model.dynamics.d)
        np.testing.assert_array_equal(a, b)
    labels = np.random.default_rng(1004).normal(size=(5, 100, 2))
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, q, V)
    changed_report, _ = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels+100), model, q, V)
    np.testing.assert_array_equal(V, original_V)
    assert runner.parameter_hash(runner.mean_parameters(model, q)) == original_hash
    for h in (1, 4, 12):
        expected = predictions['gaussian_closure'][h][..., 0]-conditional_response(labels[:, ORIGINS], h)[..., 0]
        np.testing.assert_allclose(errors['gaussian_closure'][h], expected)
        assert report['conditional_spread_rmse_bp']['gaussian_closure'][str(h)] == pytest.approx(np.sqrt(np.mean(expected**2)))
        assert report['forecast']['gaussian_closure'][str(h)]['conditional_spread_signed_mean_bias_bp'] == pytest.approx(expected.mean())
        difference = predictions['gaussian_closure'][h][..., 0]-predictions['quadratic_point'][h][..., 0]
        assert report['closure_minus_point_mean_spread_bp'][str(h)] == pytest.approx(difference.mean())
        assert changed_report['forecast']['gaussian_closure'][str(h)]['realized_channels'] == report['forecast']['gaussian_closure'][str(h)]['realized_channels']
    # Failing closure does not delete finite point/reference scores.
    monkeypatch.setattr(runner, 'closure_forecast', lambda *args: (None, {'valid': False, 'reason': 'toy invalid covariance'}))
    failed, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, q, V)
    assert not failed['decisions']['mechanistic']['passed']
    assert failed['forecast']['quadratic_point']['12']['available']
    assert not failed['forecast']['gaussian_closure']['12']['available']


def test_two_separate_gates_and_only_prescribed_bootstrap():
    gate = decisions([1., 1.05, .75], [1., 1., 1.], [1., 1., .5], True)
    assert gate['mechanistic']['passed'] and not gate['practical']['passed']
    assert decisions([1., 1.05, .95], [1., 1., 2.], [1., 1., 1.], True)['practical']['passed']
    assert not decisions([1., 1.05001, .75], [1., 1., 1.], [1., 1., 1.], True)['mechanistic']['passed']
    assert not decisions([1., 1.05, .75001], [1., 1., 1.], [1., 1., 1.], True)['mechanistic']['passed']
    assert not decisions([1., None, None], [1., 1., 1.], [1., 1., 1.], False)['mechanistic']['passed']
    rng = np.random.default_rng(1005)
    a, b = rng.normal(size=(2, 75, 85))
    a *= np.linspace(.4, 2, 75)[:, None]
    report = paired_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(130))
    values = []
    for _ in range(2000):
        indices = rng.integers(0, 75, 75)
        values.append(1-np.sqrt(np.mean(a[indices]**2))/np.sqrt(np.mean(b[indices]**2)))
    np.testing.assert_allclose(report['percentile_95_interval'], np.quantile(values, [.025, .975]), atol=1e-15)
    assert paired_bootstrap(a, a)['percentile_95_interval'] == [0, 0]


@pytest.mark.parametrize('failure', [None, 'parity', 'validation', 'test', 'propagation'])
def test_freeze_validation_inspected_refusal_and_failure_lifecycle(monkeypatch, tmp_path, failure):
    runner = runner_module(monkeypatch)
    path = tmp_path/'result.json'
    monkeypatch.setattr(runner, 'RESULT', path)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze')
    events, fits = [], []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed == 129:
            saved = json.loads(path.read_text())
            assert saved['validation_persisted_before_test'] and 'validation' in saved
            assert 'inspected' in saved['test_root_status']
        return SimpleNamespace(observations=np.zeros((n, t, 3)))  # No labels to fitting.
    monkeypatch.setattr(runner, 'generate_histories', generate)  # Stub, no generation of129.
    def fit(y):
        fits.append('mean')
        return SimpleNamespace(encoder=SimpleNamespace(encode=lambda y: np.zeros((len(y), 85, 2))))
    monkeypatch.setattr(runner, 'fit_budget', fit)
    def qfit(z):
        fits.append('quadratic')
        return None
    monkeypatch.setattr(runner.QuadraticTransition, 'fit', qfit)
    monkeypatch.setattr(runner, 'mean_parameters', lambda *args: {'toy': [1.]})
    def verify(*args):
        if failure == 'parity':
            raise ValueError('toy parity failure')
        return {'passed': True}
    monkeypatch.setattr(runner, 'verify_parameter_parity', verify)
    monkeypatch.setattr(runner, 'freeze_arrays', lambda *args: None)
    def covariance(*args):
        saved = json.loads(path.read_text())
        assert saved['mean_arrays_read_only_before_covariance'] and saved['parameter_parity']['passed']
        fits.append('covariance')
        return np.eye(2), {'toy': True}
    monkeypatch.setattr(runner, 'residual_diagnostics', covariance)
    diag = {'all_forecasts_finite': failure != 'propagation'}
    monkeypatch.setattr(runner, 'predict', lambda *args: ({}, diag))
    def evaluate(*args):
        if failure == 'validation' and len(events) == 2 or failure == 'test' and len(events) == 3:
            raise ValueError('toy evaluation failure')
        conditional = {k: {str(h): x for h in (1, 4, 12)} for k, x in (('gaussian_closure', .7), ('quadratic_point', 1.), ('recursive', .5))}
        errors = {k: {12: np.ones((75, 85))} for k in conditional}
        return {'decisions': {}, 'prediction_diagnostics': diag, 'conditional_spread_rmse_bp': conditional}, errors
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    if failure in ('parity', 'validation', 'test'):
        with pytest.raises(ValueError, match='failure'):
            runner.run()
        assert json.loads(path.read_text())['status'] == 'failed; retained without rerun'
    else:
        runner.run()
        saved = json.loads(path.read_text())
        assert saved['decisions']['mechanistic']['passed'] == (failure is None)
        assert not saved['decisions']['practical']['passed']
        assert saved['h12_conditional_bootstrap']['available'] == (failure is None)
    assert events == ([125] if failure == 'parity' else [125, 126] if failure == 'validation' else [125, 126, 129])
    assert fits == (['mean', 'quadratic'] if failure == 'parity' else ['mean', 'quadratic', 'covariance'])
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        runner.run()


def test_dirty_tree_refuses_before_generation(monkeypatch, tmp_path):
    runner = runner_module(monkeypatch)
    monkeypatch.setattr(runner, 'RESULT', tmp_path/'unused.json')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *args, **kw: ' M toy.py')
    monkeypatch.setattr(runner, 'generate_histories', lambda *args, **kw: pytest.fail('must not generate'))
    with pytest.raises(SystemExit, match='Commit EXP-010'):
        runner.run()

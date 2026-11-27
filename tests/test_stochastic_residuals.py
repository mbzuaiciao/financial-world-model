"""Independent toy checks only; no new test simulates fresh root 119."""
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.baselines import ORIGINS
from financial_world_model.latent_dynamics import LatentDynamics
from financial_world_model.stochastic_residuals import (
    covariance_info, feasibility_gate, fit_residual_law, gaussian_score,
    paired_nll_bootstrap, paired_residuals, propagate_covariance,
    residual_diagnostics, residual_noise_map, second_moment, spread_path,
)


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_stochastic_residuals', Path('scripts/run_stochastic_residuals.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_model():
    dynamics = LatentDynamics(np.array([[.5, .25], [0, .7]]), np.array([.1, -.2]),
                              np.array([[2., -1.], [1., .2], [.2, 1.]]), np.array([100., 0., 0.]))
    return SimpleNamespace(dynamics=dynamics, encoder=SimpleNamespace(encode=lambda y: y[:, ORIGINS, :2].copy()))


def test_hand_computed_covariance_cross_terms_h1_and_cumulative_variance():
    model = toy_model()
    C = np.array([[.3, .05, .2], [.05, .4, -.1], [.2, -.1, 2.]])
    expected = np.array([[2., .5, .22], [.5, 3.4, 1.11], [.22, 1.11, 3.696]])
    actual = propagate_covariance(model.dynamics.F, model.dynamics.G[0], C, weeks=3)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert actual.sum() == pytest.approx(12.756)
    # No innovation/observation variance is added to h1 beyond Cee.
    assert actual[0, 0] == C[2, 2]
    assert actual[0, 1] == pytest.approx(.5)
    without_cross = C.copy()
    without_cross[2, :2] = without_cross[:2, 2] = 0
    plain = propagate_covariance(model.dynamics.F, model.dynamics.G[0], without_cross, weeks=3)
    np.testing.assert_array_equal(np.diag(plain), np.diag(actual))
    assert plain[0, 1] == 0 and plain.sum() != actual.sum()


def test_full_linear_map_and_marginal_recursion_independently():
    model = toy_model()
    F, g = model.dynamics.F, model.dynamics.G[0]
    C = np.array([[.3, .05, .2], [.05, .4, -.1], [.2, -.1, 2.]])
    # Independent symbolic recurrence: inject basis columns, no matrix powers.
    state = np.zeros((2, 36))
    rows = []
    for j in range(12):
        row = g @ state
        row[3*j+2] += 1
        rows.append(row)
        state = F @ state
        state[:, 3*j:3*j+2] += np.eye(2)
    rows = np.array(rows)
    np.testing.assert_allclose(residual_noise_map(F, g), rows)
    expected = np.empty((12, 12))
    for j in range(12):
        for k in range(12):
            expected[j, k] = sum(rows[j, 3*r:3*r+3] @ C @ rows[k, 3*r:3*r+3] for r in range(12))
    actual = propagate_covariance(F, g, C)
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    P = np.zeros((2, 2))
    for j in range(12):
        assert actual[j, j] == pytest.approx(g @ P @ g+C[2, 2])
        for k in range(j+1, 12):
            # Horizon j+1 vs k+1: preceding latent uncertainty plus same-step e/u term.
            cov = g @ P @ np.linalg.matrix_power(F, k-j).T @ g+C[2, :2] @ np.linalg.matrix_power(F, k-j-1).T @ g
            assert actual[j, k] == pytest.approx(cov)
        P = F @ P @ F.T+C[:2, :2]
    np.testing.assert_allclose(actual, actual.T)
    assert np.linalg.eigvalsh(actual).min() > 0


def test_training_alignment_centering_and_within_history_diagnostics():
    model = toy_model()
    y = np.random.default_rng(701).normal(size=(2, 100, 3))
    y[1] += [50, -100, 300]
    residual, current = paired_residuals(model, y)
    for n in range(2):
        for j, t in enumerate(range(3, 87)):
            np.testing.assert_allclose(residual[n, j, :2], y[n, t+1, :2]-model.dynamics.F @ y[n, t, :2]-model.dynamics.b)
            assert residual[n, j, 2] == pytest.approx(y[n, t+1, 0]-model.dynamics.G[0] @ y[n, t, :2]-100)
            np.testing.assert_array_equal(current[n, j], y[n, t, :2])
    law = fit_residual_law(model, y)
    flat = residual.reshape(-1, 3)
    np.testing.assert_allclose(law.residual_mean, flat.mean(axis=0))
    np.testing.assert_allclose(law.joint_covariance, np.cov(flat, rowvar=False, ddof=0))
    means = spread_path(model, y)
    errors = np.stack([y[:, ORIGINS+h, 0] for h in range(1, 13)], axis=-1)-means
    expected = sum(np.outer(row, row) for row in errors.reshape(-1, 12))/170
    np.testing.assert_allclose(law.direct_spread_second_moment, expected)
    assert not np.allclose(expected, np.cov(errors.reshape(-1, 12), rowvar=False, ddof=0))
    diagnostics = residual_diagnostics(model, y)
    assert diagnostics['lag_pairs_per_history'] == 83
    for coordinate in range(3):
        a, b = residual[:, :-1, coordinate].ravel(), residual[:, 1:, coordinate].ravel()
        assert diagnostics['lag_one_pearson_per_coordinate'][coordinate] == pytest.approx(np.corrcoef(a, b)[0, 1])
        for j in range(2):
            assert diagnostics['correlation_residual_with_current_z'][coordinate][j] == pytest.approx(np.corrcoef(flat[:, coordinate], current.reshape(-1, 2)[:, j])[0, 1])
    # Boundary pairs must not be created by flattening entire histories first.
    wrong = np.corrcoef(flat[:-1, 0], flat[1:, 0])[0, 1]
    assert abs(wrong-diagnostics['lag_one_pearson_per_coordinate'][0]) > 1e-5
    changed = y.copy()
    changed[:, 88:] += 10000
    # Paired covariance uses t<=86 and targets<=87; these future values cannot affect it.
    np.testing.assert_array_equal(fit_residual_law(model, changed).joint_covariance, law.joint_covariance)
    np.testing.assert_array_equal(spread_path(model, changed), means)
    assert list(inspect.signature(fit_residual_law).parameters) == ['model', 'observations']


def test_gaussian_scores_scalar_floors_covariance_validity_and_gate_boundaries():
    score, nll = gaussian_score(np.zeros((2, 2)), 4., np.array([[-4, -2], [0, 2]]))
    assert score['coverage_90'] == .75
    assert score['average_width'] == pytest.approx(4*1.6448536269514722)
    np.testing.assert_allclose(nll, .5*(np.log(8*np.pi)+np.array([[16, 4], [0, 4]])/4))
    assert score['gaussian_nll'] == pytest.approx(nll.mean())
    assert not score['scalar_floor_applied']
    floor, _ = gaussian_score(np.zeros(3), 0., np.zeros(3))
    assert floor['variance_used'] == 1e-6 and floor['predictions_affected_by_floor'] == 3
    assert feasibility_gate([.85, .9, .95], [0., 0., .01])['passed']
    assert not feasibility_gate([.85, .9, .95], [0., 0., .010001])['passed']
    assert not feasibility_gate([.84999, .9, .95], [0., 0., 0.])['passed']
    assert not feasibility_gate([.9, np.nan, .9], [0., 0., 0.])['passed']
    assert covariance_info(np.zeros((3, 3)))['rank'] == 0
    for matrix in (np.diag([1., -1.]), np.eye(2)*np.nan):
        with pytest.raises(ValueError):
            covariance_info(matrix)
    with pytest.raises(ValueError):
        gaussian_score(np.zeros(3), np.inf, np.zeros(3))


def test_bootstrap_shared_histories_and_median_inside_draw():
    differences = np.random.default_rng(702).normal(size=(3, 75, 85))
    differences *= np.linspace(.1, 2, 75)[None, :, None]
    result = paired_nll_bootstrap(differences)
    rng = np.random.Generator(np.random.PCG64(120))
    draws = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        draws.append(np.median([differences[root, idx].mean() for root in range(3)]))
    np.testing.assert_allclose(result['percentile_95_interval'], np.percentile(draws, [2.5, 97.5]))
    assert result['median_h12_nll_difference'] == pytest.approx(np.median(differences.mean(axis=(1, 2))))
    assert paired_nll_bootstrap(np.zeros((3, 75, 85)))['interval_contains_zero']
    with pytest.raises(ValueError):
        paired_nll_bootstrap(differences[:2])


def test_frozen_means_parity_causal_evaluation_and_training_only_fit(monkeypatch):
    import copy
    from financial_world_model.sample_efficiency import fit_budget
    runner = runner_module(monkeypatch)
    y = np.random.default_rng(703).normal(size=(20, 100, 3))*[30, 1, 1]+[100, 0, 0]
    model = fit_budget(y)
    before = runner.parameter_hash(model)
    parameters = runner.mean_parameters(model)
    assert runner.verify_reference_parity(parameters, parameters)['max_absolute_difference'] == 0
    corrupted = copy.deepcopy(parameters)
    corrupted['dynamics']['b'][0] += .1
    with pytest.raises(AssertionError):
        runner.verify_reference_parity(parameters, corrupted)
    law = fit_residual_law(model, y)
    snapshots = {key: value.copy() for key, value in vars(law).items()}
    means = spread_path(model, y)
    for h in (1, 4, 12):
        np.testing.assert_allclose(means[..., h-1], model.predict(y)['recursive'][h][..., 0], atol=1e-12)
    # Alter observations before/after one causal window, preserving that origin's forecasts.
    changed = y.copy()
    changed[:, :7] += 1000
    changed[:, 11:] -= 1000
    np.testing.assert_array_equal(means[:, 7], spread_path(model, changed)[:, 7])
    holdout = y+np.array([20, .5, -.5])
    histories = SimpleNamespace(observations=holdout, evaluation_only_states=np.zeros((20, 100, 2)))
    report, delta = runner.evaluate(histories, model, law, runner.raw_variances(model, y))
    actual = np.stack([holdout[:, ORIGINS+h, 0] for h in range(1, 13)], axis=-1)
    predicted = spread_path(model, holdout)
    empirical = (actual-predicted).reshape(-1, 12)
    np.testing.assert_allclose(report['empirical_error_second_moment'], empirical.T @ empirical/len(empirical))
    for name, covariance in [('propagated', law.propagated_spread_covariance), ('direct_same_mean', law.direct_spread_second_moment)]:
        expected, _ = gaussian_score(predicted.sum(axis=-1), covariance.sum(), actual.sum(axis=-1))
        assert report['path_sum_12w'][name]['gaussian_nll'] == pytest.approx(expected['gaussian_nll'])
    assert delta.shape == (20, 85)
    assert runner.parameter_hash(model) == before
    for key in snapshots:
        np.testing.assert_array_equal(getattr(law, key), snapshots[key])


@pytest.mark.parametrize('fail_one', [False, True])
def test_runner_freeze_validation_failed_fit_and_overwrite_guards(monkeypatch, tmp_path, fail_one):
    import json
    runner = runner_module(monkeypatch)
    path = tmp_path/'result.json'
    monkeypatch.setattr(runner, 'RESULT', path)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-commit')
    seeds, fits = [], []
    def generate(n, t, *, seed):
        seeds.append(seed)
        if seed == 119:
            saved = json.loads(path.read_text())
            assert saved['all_fits_and_validation_persisted_before_test']
            assert 'inspected' in saved['test_root_status']
            assert len(saved['training_runs']) == 3
            assert all('validation' in record for record in saved['training_runs'].values())
        # No simulator invocation: this is only a lifecycle stub.
        return SimpleNamespace(observations=np.zeros((n, t, 3)))
    monkeypatch.setattr(runner, 'generate_histories', generate)
    monkeypatch.setattr(runner, 'known_reference', lambda h: {})
    def fit(y):
        fits.append(y.shape)
        if fail_one and len(fits) == 1:
            raise ValueError('toy invalid covariance/fit; no replacement')
        return SimpleNamespace()
    monkeypatch.setattr(runner, 'fit_budget', fit)
    monkeypatch.setattr(runner, 'mean_parameters', lambda m: {})
    monkeypatch.setattr(runner, 'parameter_hash', lambda m: 'toy-fixed-parameters')
    monkeypatch.setattr(runner, 'verify_reference_parity', lambda *a: {'max_absolute_difference': 0.})
    monkeypatch.setattr(runner, 'fit_residual_law', lambda *a: SimpleNamespace(joint_covariance=np.eye(3), residual_mean=np.zeros(3), propagated_spread_covariance=np.eye(12), direct_spread_second_moment=np.eye(12)))
    monkeypatch.setattr(runner, 'raw_variances', lambda *a: {1: 1., 4: 1., 12: 1.})
    monkeypatch.setattr(runner, 'residual_diagnostics', lambda *a: {})
    def evaluate(*args):
        return {'marginal_gaussian': {'propagated': {str(h): {'coverage_90': .9} for h in (1, 4, 12)}},
                'propagated_minus_direct_nll': {str(h): .005 for h in (1, 4, 12)}}, np.ones((75, 85))*.005
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    runner.run()
    saved = json.loads(path.read_text())
    assert seeds == [102, 112, 113, 114, 119]
    assert fits == [(20, 100, 3)]*3
    assert saved['decisions']['passing_roots'] == 3-int(fail_one)
    assert saved['decisions']['primary_feasibility_signal']
    assert saved['h12_nll_bootstrap']['available'] is (not fail_one)
    if fail_one:
        assert saved['training_runs']['112']['fit_status'].startswith('failed')
        assert saved['training_runs']['112']['test']['metrics'] is None
        assert not saved['test_summary']['available']
    with pytest.raises(SystemExit, match='Refusing overwrite'):
        runner.run()
    assert seeds == [102, 112, 113, 114, 119]

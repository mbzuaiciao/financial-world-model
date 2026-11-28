"""EXP-013 toy checks only; fresh roots148/149/150 are always mocked."""
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.baselines import HORIZONS
from financial_world_model.competing_worlds import (
    Candidate, gaussian_log_scores, normalize_log_scores, rolling_weights,
    mix_forecasts, predict, practical_gate, history_bootstrap,
)
from financial_world_model.gaussian_moments import GaussianQuadratic, closure_forecast
from financial_world_model.reliability_monitor import one_step_residuals


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_competing_worlds', 'scripts/run_competing_worlds.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def toy_candidates():
    # Real fitted encoders/closures, entirely artificial observations, no simulator.
    y = np.random.default_rng(1040).normal(size=(5, 100, 3))+[100, 0, 0]
    return y, [Candidate.fit(y+shift, nonlinear=nonlinear)[0]
               for shift, nonlinear in ((0, False), (.2, False), (.5, True))]


def test_centered_native_covariance_training_rows_and_read_only_fit():
    y, candidates = toy_candidates()
    for candidate in candidates:
        rows = one_step_residuals(y if candidate is candidates[0] else
            y+(.2 if candidate is candidates[1] else .5), candidate.model).reshape(-1, 3)
        assert len(rows) == 425
        np.testing.assert_allclose(candidate.covariance, np.cov(rows, rowvar=False, ddof=0), atol=1e-13)
        assert not candidate.covariance.flags.writeable
        for obj in (candidate.model.encoder, candidate.model.rrr, candidate.model.dynamics,
                    *candidate.model.direct.values(), *candidate.model.raw.values(), candidate.quadratic):
            if obj is not None:
                assert all(not a.flags.writeable for a in vars(obj).values() if isinstance(a, np.ndarray))
        if candidate.V is not None:
            assert not candidate.V.flags.writeable
    assert list(inspect.signature(Candidate.fit).parameters) == ['observations', 'nonlinear']


def test_gaussian_log_density_independent_formula_and_zero_mean_law():
    covariance = np.array([[4., .2, .3], [.2, 2., .1], [.3, .1, 1.]])
    residuals = np.array([[[1., 2., 3.], [5., -2., 1.]]])
    actual = gaussian_log_scores(residuals, covariance)
    expected = [-.5*(3*np.log(2*np.pi)+np.linalg.slogdet(covariance)[1]+r @ np.linalg.solve(covariance, r))
                for r in residuals[0]]
    np.testing.assert_allclose(actual[0], expected, atol=1e-14)
    assert not np.allclose(actual, gaussian_log_scores(residuals-residuals.mean(axis=1, keepdims=True), covariance))
    for matrix in (np.zeros((3, 3)), np.diag([1., 1., -1.]), np.full((3, 3), np.nan)):
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            gaussian_log_scores(residuals, matrix)
    with pytest.raises(ValueError):
        gaussian_log_scores(np.full((1, 1, 3), np.inf), covariance)


def test_stable_normalization_equal_priors_summed_not_averaged_and_ties():
    w, logw = normalize_log_scores([[0., 0, 0], [-100000., -100001., -100002.], [0., -1000., -2000.]])
    np.testing.assert_allclose(w[0], np.ones(3)/3)
    np.testing.assert_allclose(w[1], np.exp([0, -1, -2])/np.exp([0, -1, -2]).sum())
    np.testing.assert_array_equal(w[2], [1, 0, 0])
    assert np.argmax(w[0]) == 0 and np.isfinite(logw).all()
    np.testing.assert_allclose(w.sum(axis=-1), 1.)
    summed, _ = normalize_log_scores([0., 12., 24.])
    averaged, _ = normalize_log_scores([0., 1., 2.])
    assert not np.allclose(summed, averaged)
    with pytest.raises(ValueError): normalize_log_scores([0, np.nan, 1])


def test_rolling_likelihood_exact_resolved_timing_and_independent_arithmetic():
    y = np.random.default_rng(1041).normal(size=(2, 100, 3))
    cs = [SimpleNamespace(model=SimpleNamespace(
        encoder=SimpleNamespace(encode=lambda obs, origins: obs[:, origins]),
        dynamics=SimpleNamespace(forecast=lambda z, h, j=j: .4*z+j)), covariance=np.eye(3)*(j+1)) for j in range(3)]
    weights, _, logs, sums = rolling_weights(y, cs)
    for n in range(2):
        for i, t in enumerate(range(15, 88)):
            scores = []
            for j in range(3):
                total = 0.
                for k in range(t-12, t):
                    r = y[n, k+1]-(.4*y[n, k]+j)
                    total += -.5*(3*np.log(2*np.pi)+3*np.log(j+1)+(r @ r)/(j+1))
                scores.append(total)
            np.testing.assert_allclose(sums[n, i], scores, atol=1e-12)
            expected = np.exp(scores-np.max(scores)); expected /= expected.sum()
            np.testing.assert_allclose(weights[n, i], expected, atol=1e-14)
    assert logs.shape == (2, 84, 3)
    changed = y.copy(); changed[:, 16:] += 1000
    after, _, _, _ = rolling_weights(changed, cs)
    np.testing.assert_array_equal(after[:, 0], weights[:, 0])
    changed = y.copy(); changed[:, 15] += 1000
    after, _, _, _ = rolling_weights(changed, cs)
    assert not np.array_equal(after[:, 0], weights[:, 0])


def test_same_weights_all_horizons_channels_and_individual_predictions_unchanged():
    weights = np.array([[[.2, .3, .5], [.8, .1, .1]]])
    ps = [{h: np.full((1, 2, 3), j+2*h, float) for h in HORIZONS} for j in range(3)]
    result = mix_forecasts(ps, weights)
    for h in HORIZONS:
        expected = np.array([.3+2*.5, .1+2*.1])+2*h
        np.testing.assert_allclose(result['weighted'][h], np.broadcast_to(expected[None, :, None], (1, 2, 3)))
        np.testing.assert_allclose(result['equal_weight'][h], 1+2*h)
        for j, w in enumerate(('A', 'B', 'C')):
            assert result[w][h] is ps[j][h]


def test_real_encoder_future_isolation_and_closure_h_minus_one():
    y, cs = toy_candidates()
    original = predict(y, cs)
    for t in (15, 40, 87):
        changed = y.copy(); changed[:, t+1:] += .5
        after = predict(changed, cs)
        end = t-15+1
        for method in original[0]:
            for h in HORIZONS:
                np.testing.assert_array_equal(after[0][method][h][:, :end], original[0][method][h][:, :end])
        for j in (1, 2, 4):
            np.testing.assert_array_equal(after[j][:, :end], original[j][:, :end])
    c = cs[2]
    z = c.model.encoder.encode(y, np.arange(15, 88))
    forecasts, _ = c.forecast(y)
    np.testing.assert_array_equal(forecasts[1], c.model.dynamics.forecast(z, 1))
    for h in (4, 12):
        expected, diag = closure_forecast(z, h, GaussianQuadratic.from_transition(c.quadratic), c.V,
                                         c.model.dynamics.G, c.model.dynamics.d)
        assert diag['transitions'] == h-1 and diag['initial_covariance_zero']
        np.testing.assert_array_equal(forecasts[h], expected)
    assert list(inspect.signature(predict).parameters) == ['observations', 'candidates']


def test_world_and_hidden_labels_scoring_only_and_metrics(monkeypatch):
    r = runner_module(monkeypatch)
    y, cs = toy_candidates()
    labels = np.random.default_rng(1042).normal(size=(5, 100, 2))
    a, errors = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), 'A', cs)
    b, _ = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels+1), 'A', cs)
    c, _ = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), 'B', cs)
    for key in ('weights', 'entropy_nats', 'resolved_one_step_log_density', 'rolling_12_log_density_sum'):
        assert a[key] == b[key] == c[key]
    for h in ('1', '4', '12'):
        for method in ('A', 'B', 'C', 'weighted', 'equal_weight'):
            assert a['forecast'][method][h]['realized_channels'] == b['forecast'][method][h]['realized_channels'] == c['forecast'][method][h]['realized_channels']
        assert a['forecast']['label_assisted_selection'][h] == a['forecast']['A'][h]
        assert c['forecast']['label_assisted_selection'][h] == c['forecast']['B'][h]
    assert a['conditional_spread_rmse_bp'] != b['conditional_spread_rmse_bp']
    assert a['forecast']['weighted']['12']['conditional_spread_rmse_bp'] == pytest.approx(np.sqrt(np.mean(errors['weighted']**2)))
    assert a['forecast']['weighted']['12']['conditional_spread_bias_bp'] == pytest.approx(errors['weighted'].mean())
    # Evaluator cannot access hidden states until predict returns.
    called = []
    real_predict = r.predict
    monkeypatch.setattr(r, 'predict', lambda *args: (called.append(True), real_predict(*args))[1])
    class Histories:
        observations = y
        @property
        def evaluation_only_states(self):
            assert called
            return labels
    r.evaluate(Histories(), 'C', cs)


def reports_with_errors(weighted=(10.5, 9.5, 9.5)):
    return {w: {'all_finite': True, 'conditional_spread_rmse_bp': {
        m: {'12': value} for m, value in (('A', 10.), ('equal_weight', 10.), ('weighted', weighted[j]))}}
        for j, w in enumerate(('A', 'B', 'C'))}


def test_exact_practical_gate_boundaries_each_condition_and_invalid_fail_closed():
    reports = reports_with_errors()
    result = practical_gate(reports, True)
    assert result['passed'] and len(result['criteria']) == 5
    for values in ((10.50001, 9.5, 9.5), (10.5, 9.50001, 9.5), (10.5, 9.5, 9.50001)):
        assert not practical_gate(reports_with_errors(values), True)['passed']
    for w in ('B', 'C'):
        reports = reports_with_errors()
        reports[w]['conditional_spread_rmse_bp']['equal_weight']['12'] = 9.
        assert not practical_gate(reports, True)['passed']
    assert not practical_gate(reports, False)['available']
    reports['C']['conditional_spread_rmse_bp']['weighted']['12'] = float('nan')
    assert not practical_gate(reports, True)['available']


def test_bootstrap_independent_worlds_paired_methods_pooled_rmse_not_mean_rmse():
    grid = np.arange(75*73).reshape(75, 73)/5000
    errors = {'B': {'weighted': grid+.3, 'equal_weight': grid+1},
              'C': {'weighted': grid[::-1]+.6, 'equal_weight': grid+.8}}
    actual = history_bootstrap(errors)
    rng = np.random.Generator(np.random.PCG64(151))
    distributions, points = [], []
    for w in ('B', 'C'):
        indices = rng.integers(0, 75, (2000, 75))
        a, b = (errors[w][m] for m in ('weighted', 'equal_weight'))
        expected = np.array([1-np.sqrt(np.mean(a[i]**2)/np.mean(b[i]**2)) for i in indices])
        distributions.append(expected)
        points.append(1-np.sqrt(np.mean(a*a)/np.mean(b*b)))
    np.testing.assert_allclose(actual['percentile_95_interval'], np.quantile(np.mean(distributions, axis=0), [.025, .975]), atol=1e-15)
    assert actual['equal_world_mean_relative_reduction'] == pytest.approx(np.mean(points))
    bad = {'B': {m: np.ones((75, 72)) for m in ('weighted', 'equal_weight')}}
    with pytest.raises(ValueError): history_bootstrap(bad)


@pytest.mark.parametrize('failure', [None, 'fit', 'validation_B', 'tests_B', 'generation_C', 'bootstrap'])
def test_fixed_lifecycle_persistence_inspection_failures_and_overwrite(monkeypatch, tmp_path, failure):
    r = runner_module(monkeypatch)
    path = tmp_path/'results.json'
    monkeypatch.setattr(r, 'RESULT', path)
    monkeypatch.setattr(r.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(r.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze' if 'rev-parse' in cmd else 'AGENTS.md')
    generated, fitted, scored, bootstraps = [], [], [], []
    def generate(n, t, *, seed):
        generated.append(seed)
        if seed >= 145:
            saved = json.loads(path.read_text())
            assert saved['all_fits_persisted_before_evaluation']
            assert len(saved['candidates']) == 3 and saved['frozen_candidates_sha256']
        if seed >= 148:
            saved = json.loads(path.read_text())
            assert saved['validation_persisted_before_tests'] and len(saved['validation']) == 3
            assert f'{seed} inspected' in saved['test_root_status'][{148:'A',149:'B',150:'C'}[seed]]
        if seed == 150 and failure == 'generation_C': raise ValueError('toy generation failure')
        return SimpleNamespace(observations=np.full((n, t, 3), seed, float))
    for module in r.WORLDS.values():
        monkeypatch.setattr(module, 'generate_histories', generate)
    def fit(y, nonlinear=False):
        seed = int(y[0, 0, 0]); fitted.append((seed, nonlinear))
        assert y.shape == (350, 100, 3)
        if failure == 'fit': raise ValueError('toy non-PD covariance')
        return seed, {'toy': True}
    monkeypatch.setattr(r.Candidate, 'fit', fit)
    monkeypatch.setattr(r, 'candidate_record', lambda c: {'toy': c})
    def evaluate(histories, world, candidates):
        seed = int(histories.observations[0, 0, 0]); scored.append(seed)
        stage = 'validation' if seed < 148 else 'tests'
        if failure == stage+'_'+world: raise ValueError('toy split failure')
        report = reports_with_errors()[world]
        err = {m: np.full((75, 73), 1. if m == 'weighted' else 2.) for m in ('weighted', 'equal_weight')}
        return report, err
    monkeypatch.setattr(r, 'evaluate', evaluate)
    def bootstrap(errors):
        bootstraps.append(1)
        if failure == 'bootstrap': raise ValueError('toy bootstrap failure')
        return {'available': True}
    monkeypatch.setattr(r, 'history_bootstrap', bootstrap)
    if failure == 'fit':
        with pytest.raises(ValueError): r.run()
        saved = json.loads(path.read_text())
        assert generated == [142] and fitted == [(142, False)]
        assert saved['status'] == 'failed; retained without rerun' and not saved['practical_decision']['passed']
    else:
        r.run(); saved = json.loads(path.read_text())
        assert generated == list(range(142, 151))
        assert fitted == [(142, False), (143, False), (144, True)]
        assert scored == [145, 146, 147, 148, 149]+([] if failure == 'generation_C' else [150])
        assert saved['practical_decision']['passed'] == (failure in (None, 'bootstrap'))
        assert saved['all_parameters_unchanged_after_evaluation']
        assert len(saved['failures']) == (0 if failure is None else 1)
        assert bootstraps == ([] if failure in ('tests_B', 'generation_C') else [1])
    with pytest.raises(SystemExit, match='Refusing to overwrite'): r.run()


def test_dirty_freeze_and_existing_partial_record_refuse_before_generation(monkeypatch, tmp_path):
    r = runner_module(monkeypatch)
    monkeypatch.setattr(r, 'RESULT', tmp_path/'result.json')
    monkeypatch.setattr(r.subprocess, 'check_output', lambda *args, **kwargs: ' M toy.py')
    with pytest.raises(SystemExit, match='Commit EXP-013'): r.run()
    assert not r.RESULT.exists()
    r.RESULT.write_text('{')
    with pytest.raises(SystemExit, match='Refusing to overwrite'): r.run()


def test_covariance_centering_with_biased_residuals_and_no_refit(monkeypatch):
    import financial_world_model.competing_worlds as module
    from financial_world_model.sample_efficiency import fit_budget
    y = np.random.default_rng(1043).normal(size=(5, 100, 3))
    model = fit_budget(y)
    calls = []
    monkeypatch.setattr(module, 'fit_budget', lambda obs: (calls.append(obs), model)[1])
    rows = np.random.default_rng(1044).normal(size=(5, 85, 3))+[5., -3., 2.]
    monkeypatch.setattr(module, 'one_step_residuals', lambda *args: rows)
    candidate, diag = Candidate.fit(y)
    flat = rows.reshape(-1, 3)
    expected = sum(np.outer(r-flat.mean(axis=0), r-flat.mean(axis=0)) for r in flat)/425
    np.testing.assert_allclose(candidate.covariance, expected, atol=1e-14)
    assert not np.allclose(candidate.covariance, flat.T @ flat/425)
    np.testing.assert_allclose(diag['residual_mean_native'], flat.mean(axis=0))
    assert len(calls) == 1 and calls[0] is y
    monkeypatch.setattr(module, 'one_step_residuals', lambda *args: np.ones((5, 85, 3)))
    with pytest.raises((ValueError, np.linalg.LinAlgError)): Candidate.fit(y)
    monkeypatch.setattr(module, 'one_step_residuals', lambda *args: np.full((5, 85, 3), np.nan))
    with pytest.raises(ValueError): Candidate.fit(y)


def test_failed_closure_retained_as_exception_without_dropping_origins(monkeypatch):
    import financial_world_model.competing_worlds as module
    y, candidates = toy_candidates()
    monkeypatch.setattr(module, 'closure_forecast', lambda *args: (None, {'valid': False, 'reason': 'toy nonfinite propagation'}))
    with pytest.raises(ValueError, match='Failed candidate propagation'):
        predict(y, candidates)

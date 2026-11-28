"""EXP-012 toy checks. Never generate fresh research roots138/139/140."""
import copy
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.reliability_monitor import (
    MONITORED_ORIGINS, ResidualMonitor, average_ranks, auroc, calibrate,
    detection_gate, error_group, independent_alert_bootstrap, one_step_residuals,
    reliability_report, score_summary, spearman,
)
from financial_world_model.sample_efficiency import fit_budget


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_reliability_monitor', 'scripts/run_reliability_monitor.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def simple_model():
    return SimpleNamespace(encoder=SimpleNamespace(encode=lambda y, origins: y[:, origins]),
                           dynamics=SimpleNamespace(forecast=lambda z, h: .4*z+np.array([2., -1., .5])))


def test_training_only_uncentered_residual_and_centered_marginal_matrices():
    y = np.random.default_rng(1013).normal(size=(5, 100, 3))+[10, 2, -1]
    model = simple_model()
    monitor, diag = ResidualMonitor.fit(y, model)
    rows = np.array([y[n, k+1]-(.4*y[n, k]+[2, -1, .5]) for n in range(5) for k in range(3, 88)])
    expected_M = sum(np.outer(x, x) for x in rows)/425
    np.testing.assert_allclose(monitor.M, expected_M, rtol=1e-14)
    assert not np.allclose(monitor.M, np.cov(rows, rowvar=False, ddof=0))
    np.testing.assert_allclose(monitor.observation_mean, y.mean(axis=(0, 1)))
    np.testing.assert_allclose(monitor.D, np.cov(y.reshape(-1, 3), rowvar=False, ddof=0))
    assert diag['residual_rows'] == 425 and diag['observation_rows'] == 500
    assert all(not x.flags.writeable for x in vars(monitor).values())
    assert list(inspect.signature(ResidualMonitor.fit).parameters) == ['observations', 'model']
    assert list(inspect.signature(ResidualMonitor.scores).parameters) == ['self', 'observations', 'model']


def test_scores_independent_loop_arithmetic_and_matching_resolution_timestamps():
    y = np.random.default_rng(1014).normal(size=(3, 100, 3))
    model = simple_model()
    M = np.array([[2., .1, .3], [.1, 1., .2], [.3, .2, 3.]])
    D = np.diag([3., 2., 1.])
    mu = np.array([1., -.2, .4])
    monitor = ResidualMonitor(M, mu, D)
    actual = monitor.scores(y, model)
    for n in range(3):
        for j, t in enumerate(range(15, 88)):
            r = np.array([y[n, k+1]-(.4*y[n, k]+[2, -1, .5]) for k in range(t-12, t)])
            obs = y[n, t-11:t+1]-mu
            expected_r = sum(x @ np.linalg.solve(M, x) for x in r)/12
            expected_o = sum(x @ np.linalg.solve(D, x) for x in obs)/12
            assert actual['prediction_residual'][n, j] == pytest.approx(expected_r)
            assert actual['marginal_observation'][n, j] == pytest.approx(expected_o)
    # Both last resolved terms use y15; neither consumes y16 at origin15.
    changed = y.copy(); changed[:, 16:] += 1000
    after = monitor.scores(changed, model)
    for name in actual:
        np.testing.assert_array_equal(after[name][:, 0], actual[name][:, 0])
    changed = y.copy(); changed[:, 15] += 1000
    after = monitor.scores(changed, model)
    assert all(not np.array_equal(after[name][:, 0], actual[name][:, 0]) for name in actual)
    # First comparator timestamps are y4..15; y3 only changes the residual prediction.
    changed = y.copy(); changed[:, 3] += 1000
    after = monitor.scores(changed, model)
    np.testing.assert_array_equal(after['marginal_observation'][:, 0], actual['marginal_observation'][:, 0])
    assert not np.array_equal(after['prediction_residual'][:, 0], actual['prediction_residual'][:, 0])


def test_real_encoder_causality_quantile_freeze_and_prediction_label_exclusion(monkeypatch):
    r = runner_module(monkeypatch)
    y = np.random.default_rng(1015).normal(size=(5, 100, 3))+[100, 0, 0]
    model = fit_budget(y)
    r.freeze_model(model)
    mean_hash = r.parameter_hash(r.model_parameters(model))
    monitor, _ = ResidualMonitor.fit(y, model)
    calibration = y*1.1
    scores = monitor.scores(calibration, model)
    thresholds = calibrate(scores)
    frozen = copy.deepcopy(thresholds)
    for name in scores:
        for p in (50, 75, 90, 95):
            assert thresholds[name][str(p)] == np.quantile(scores[name], p/100, method='linear')
    for t in (15, 40, 87):
        original_p, original_s, _ = r.predict_and_monitor(y, model, monitor, thresholds)
        changed = y.copy(); changed[:, t+1:] += 10000
        changed_p, changed_s, _ = r.predict_and_monitor(changed, model, monitor, thresholds)
        end = t-15+1
        for name in original_s:
            np.testing.assert_allclose(changed_s[name][:, :end], original_s[name][:, :end], atol=0, rtol=0)
        for h in (1, 4, 12):
            np.testing.assert_array_equal(changed_p[h][:, :end], original_p[h][:, :end])
    labels = np.random.default_rng(1016).normal(size=(5, 100, 2))
    a, _, flags = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), 'A', model, monitor, thresholds)
    b, _, _ = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels+2), 'A', model, monitor, thresholds)
    assert a['scores'] == b['scores'] and thresholds == frozen
    for world in ('B', 'C'):
        shifted, _, _ = r.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), world, model, monitor, thresholds)
        assert shifted['scores'] == a['scores']
        assert shifted['forecast_spread']['12']['realized_rmse_bp'] == a['forecast_spread']['12']['realized_rmse_bp']
        assert shifted['forecast_spread']['12']['conditional_rmse_bp'] != a['forecast_spread']['12']['conditional_rmse_bp']
    for h in ('1', '4', '12'):
        assert a['forecast_spread'][h]['realized_rmse_bp'] == b['forecast_spread'][h]['realized_rmse_bp']
    assert a['forecast_spread']['12']['conditional_rmse_bp'] != b['forecast_spread']['12']['conditional_rmse_bp']
    assert r.parameter_hash(r.model_parameters(model)) == mean_hash
    for obj in (model.encoder, model.rrr, model.dynamics, *model.direct.values(), *model.raw.values()):
        assert all(not x.flags.writeable for x in vars(obj).values() if isinstance(x, np.ndarray))
    assert list(inspect.signature(r.predict_and_monitor).parameters) == ['observations', 'model', 'monitor', 'thresholds']
    assert all(v.shape == (5, 73) for v in flags.values())


def test_nonfinite_or_singular_fit_fails_without_fallback(monkeypatch):
    with pytest.raises((np.linalg.LinAlgError, ValueError)):
        ResidualMonitor.fit(np.ones((5, 100, 3)), simple_model())
    y = np.random.default_rng(1017).normal(size=(5, 100, 3))
    y[0, 20, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        ResidualMonitor.fit(y, simple_model())
    import financial_world_model.reliability_monitor as module
    monkeypatch.setattr(module, 'one_step_residuals', lambda *args: np.random.default_rng(1018).normal(size=(5, 85, 3)))
    with pytest.raises(np.linalg.LinAlgError):
        ResidualMonitor.fit(np.ones((5, 100, 3)), simple_model())  # D alone singular.


def test_ties_rank_auc_and_spearman_without_scipy():
    np.testing.assert_array_equal(average_ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
    a, b = np.array([1, 2, 2, 4]), np.array([0, 2, 3])
    expected = np.mean([(x > y)+.5*(x == y) for x in a for y in b])
    assert auroc(a, b) == expected
    assert auroc(a, a) == .5 and auroc([4, 5], [1, 2]) == 1 and auroc([1], [2]) == 0
    assert auroc([], [1]) is None
    assert spearman([1, 1, 3, 4], [4, 4, 2, 1]) == pytest.approx(-1)
    assert spearman([1]*4, [1, 2, 3, 4]) is None


def test_alert_boundary_counts_empty_groups_and_risk_coverage():
    score = np.arange(12, dtype=float).reshape(2, 6)
    thresholds = {'50': 3., '75': 6., '90': 8., '95': 9.}
    conditional = score-4
    realized = conditional+10
    summary = score_summary(score, 9.)
    assert summary['alert_count'] == 2 and summary['alert_fraction'] == 2/12
    assert summary['per_history_alert_counts'] == [0, 2]
    result = reliability_report(score, thresholds, conditional, realized)
    for p in ('50', '75', '90', '95', '100'):
        mask = score <= thresholds[p] if p != '100' else np.ones_like(score, bool)
        expected = np.sqrt(np.mean(conditional[mask]**2))
        row = result['risk_coverage'][p]
        assert row['count'] == mask.sum() and row['retained_fraction'] == mask.mean()
        assert row['conditional_rmse_bp'] == expected
        assert row['conditional_rmse_ratio_to_all'] == expected/np.sqrt(np.mean(conditional**2))
    assert result['h12_groups']['alerted']['conditional_signed_bias_bp'] == np.mean(conditional[score > 9])
    empty = error_group(conditional, realized, np.zeros_like(score, bool))
    assert not empty['available'] and empty['count'] == 0 and empty['retained_fraction'] == 0
    empty_curve = reliability_report(score, {p: -1 for p in thresholds}, conditional, realized)
    assert not empty_curve['risk_coverage']['95']['available']
    assert detection_gate([.1, .5, .5])['passed']
    assert not detection_gate([.100001, .5, .5])['passed']
    assert not detection_gate([.05, .49999, .9])['passed']
    assert not detection_gate([.05, .9, None])['passed']


def test_independent_history_bootstrap_matches_separate_draw_arithmetic():
    a = np.arange(75)[:, None] > np.arange(73)[None, :]
    c = np.roll(a, 10, axis=0) | (np.arange(73)[None, :] < 10)
    actual = independent_alert_bootstrap(c, a)
    rng = np.random.Generator(np.random.PCG64(141))
    ci = rng.integers(0, 75, (2000, 75)); ai = rng.integers(0, 75, (2000, 75))
    expected = np.array([c[ci[j]].mean()-a[ai[j]].mean() for j in range(2000)])
    np.testing.assert_allclose(actual['percentile_95_interval'], np.quantile(expected, [.025, .975]), atol=1e-15)
    assert actual['C_minus_A_alert_fraction'] == pytest.approx(c.mean()-a.mean())
    paired = (c[ci].mean(axis=(1, 2))-a[ci].mean(axis=(1, 2)))
    assert not np.allclose(np.quantile(expected, [.025, .975]), np.quantile(paired, [.025, .975]))
    with pytest.raises(ValueError):
        independent_alert_bootstrap(c[:, :72], a[:, :72])


@pytest.mark.parametrize('failure', [None, 'matrix', 'calibration', 'test_B'])
def test_freeze_calibrate_inspect_overwrite_and_failure_lifecycle(monkeypatch, tmp_path, failure):
    r = runner_module(monkeypatch)
    path = tmp_path/'result.json'
    monkeypatch.setattr(r, 'RESULT', path)
    monkeypatch.setattr(r.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(r.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze' if 'rev-parse' in cmd else 'AGENTS.md')
    events, fit_calls = [], []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed in (138, 139, 140):
            saved = json.loads(path.read_text())
            assert saved['calibration_persisted_before_tests'] and 'frozen_parameters' in saved
            assert str(seed)+' inspected' in saved['test_root_status'][{138:'A',139:'B',140:'C'}[seed]]
        return SimpleNamespace(observations=np.full((n, t, 3), seed, float))  # No fit labels.
    for module in (r.simulator, r.coupled_world, r.threshold_world):
        monkeypatch.setattr(module, 'generate_histories', generate)
    def fit(y):
        assert y.shape == (350, 100, 3) and np.all(y == 136)
        fit_calls.append(1)
        return 'toy-model'
    monkeypatch.setattr(r, 'fit_budget', fit)
    monkeypatch.setattr(r, 'freeze_model', lambda *args: None)
    monkeypatch.setattr(r, 'model_parameters', lambda *args: {'toy': [1., 2.]})
    def scores(y, model):
        if failure == 'calibration': raise ValueError('toy calibration failure')
        assert np.all(y == 137)
        return {name: np.arange(75*73).reshape(75, 73)/1000 for name in r.SCORE_NAMES}
    def monitor_fit(y, model):
        assert np.all(y == 136)
        if failure == 'matrix': raise ValueError('toy non-PD matrix')
        return SimpleNamespace(M=np.eye(3), observation_mean=np.zeros(3), D=np.eye(3)), {'toy': True}
    # Array parameters only in vars(); the test monitor binds its scoring method.
    class ToyMonitor:
        def __init__(self): self.M=np.eye(3); self.observation_mean=np.zeros(3); self.D=np.eye(3)
        def scores(self,y,model): return scores(y,model)
    def create(y, model):
        monitor_fit(y, model)
        return ToyMonitor(), {'toy': True}
    monkeypatch.setattr(r.ResidualMonitor, 'fit', create)
    def evaluate(histories, world, model, monitor, thresholds):
        assert all(v['95'] == np.quantile(np.arange(75*73)/1000,.95) for v in thresholds.values())
        with pytest.raises(TypeError): thresholds['prediction_residual']['95'] = 0
        if failure == 'test_B' and world == 'B': raise ValueError('toy test failure')
        values={name: np.full((75,73),{'A':0.,'B':8.,'C':9.}[world]) for name in r.SCORE_NAMES}
        flags={k:v > thresholds[k]['95'] for k,v in values.items()}
        return {'all_finite': True, 'scores': {k:score_summary(v,thresholds[k]['95']) for k,v in values.items()}},values,flags
    monkeypatch.setattr(r, 'evaluate', evaluate)
    if failure in ('matrix', 'calibration'):
        with pytest.raises(ValueError): r.run()
        saved=json.loads(path.read_text())
        assert saved['status'] == 'failed; retained without rerun'
        assert not saved['detection_decisions']['prediction_residual']['passed']
        assert events == ([136] if failure == 'matrix' else [136,137])
    else:
        r.run(); saved=json.loads(path.read_text())
        assert events == [136,137,138,139,140]
        assert saved['detection_decisions']['prediction_residual']['passed'] == (failure is None)
        assert saved['residual_C_minus_A_bootstrap']['available']
        assert saved['all_parameters_unchanged_after_evaluation']
    assert fit_calls == [1]
    with pytest.raises(SystemExit, match='Refusing to overwrite'): r.run()


def test_dirty_freeze_refuses_before_generation(monkeypatch, tmp_path):
    r=runner_module(monkeypatch)
    monkeypatch.setattr(r,'RESULT',tmp_path/'result.json')
    monkeypatch.setattr(r.subprocess,'check_output',lambda *args,**kw:' M toy.py')
    with pytest.raises(SystemExit,match='Commit EXP-012'): r.run()
    assert not r.RESULT.exists()

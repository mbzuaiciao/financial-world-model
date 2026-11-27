"""Toy checks only: never generate fresh research root 115."""
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from financial_world_model.baselines import ORIGINS, causal_windows
from financial_world_model.jepa import ChannelScaler, context_features, training_pairs
from financial_world_model.latent_dynamics import native_affine
from financial_world_model.sample_efficiency import (
    BUDGETS, TRAIN_ROOTS, BudgetModel, comparative_signal, fit_budget, fit_probes,
    nested_prefix, paired_training_root_bootstrap, retention_gate,
)


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_sample_efficiency', Path('scripts/run_sample_efficiency.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def toy_observations(count=20):
    return np.random.default_rng(503).normal(size=(count, 100, 3)) + [100, 0, 0]


def test_nested_prefix_and_subset_preprocessing_has_no_larger_budget_leakage():
    y = toy_observations(350)
    for n in BUDGETS:
        np.testing.assert_array_equal(nested_prefix(y, n), y[:n])
        assert np.shares_memory(nested_prefix(y, n), y)
    changed = y.copy()
    changed[5:] += 10000
    a, b = fit_budget(nested_prefix(y, 5)), fit_budget(nested_prefix(changed, 5))
    for key in vars(a.encoder):
        np.testing.assert_array_equal(getattr(a.encoder, key), getattr(b.encoder, key))
    np.testing.assert_array_equal(a.encoder.channel_mean, y[:5].mean(axis=(0, 1)))
    np.testing.assert_array_equal(a.encoder.channel_scale, y[:5].std(axis=(0, 1)))
    np.testing.assert_array_equal(a.encoder.x_mean, context_features(y[:5], ChannelScaler.fit(y[:5])).reshape(-1, 12).mean(axis=0))
    assert not np.allclose(a.encoder.channel_mean, y.mean(axis=(0, 1)), atol=1e-10, rtol=0)
    for name in ('F', 'b', 'G', 'd'):
        np.testing.assert_array_equal(getattr(a.dynamics, name), getattr(b.dynamics, name))
    with pytest.raises(ValueError):
        nested_prefix(y, 10)


def test_alignment_labels_only_in_separate_probes_and_recursive_parity(monkeypatch):
    runner = runner_module(monkeypatch)
    y = toy_observations(5)
    scaler = ChannelScaler.fit(y)
    x, target = training_pairs(y, scaler)
    for i in (0, 84):
        t = ORIGINS[i]
        np.testing.assert_array_equal(x.reshape(5, 85, 12)[0, i], scaler.transform(y[0, t-3:t+1]).ravel())
        np.testing.assert_array_equal(target.reshape(5, 85, 12)[0, i], scaler.transform(y[0, t+1:t+5]).ravel())
    model = fit_budget(y)
    labels = np.random.default_rng(505).normal(size=(5, 100, 2))
    before = model.predict(y)
    probes = fit_probes(model, y, labels)
    other = fit_probes(model, y, -labels+1000)
    after = model.predict(y)
    assert list(inspect.signature(fit_budget).parameters) == ['observations']
    assert list(inspect.signature(BudgetModel.predict).parameters) == ['self', 'observations']
    for name in before:
        for h in (1, 4, 12):
            np.testing.assert_array_equal(before[name][h], after[name][h])
    assert not np.allclose(probes['rrr'].coefficients, other['rrr'].coefficients)
    # Independent scalar recurrence using native coefficients, without rollout helper.
    z = model.encoder.encode(y)
    np.testing.assert_array_equal(z, model.rrr.encode(context_features(y, scaler)))
    F, b, G, d = model.dynamics.F, model.dynamics.b, model.dynamics.G, model.dynamics.d
    for h in (1, 4, 12):
        expected = z.copy()
        for _ in range(h-1):
            p, q = expected[..., 0].copy(), expected[..., 1].copy()
            expected[..., 0] = F[0, 0]*p+F[0, 1]*q+b[0]
            expected[..., 1] = F[1, 0]*p+F[1, 1]*q+b[1]
        np.testing.assert_allclose(before['recursive'][h], expected @ G.T+d, atol=1e-12)
    np.testing.assert_allclose(before['recursive'][1], before['rrr_direct'][1], atol=1e-12)
    original = model.encoder.encode(y, np.array([3]))
    changed = y.copy()
    changed[:, 4:] += 10000
    np.testing.assert_array_equal(original, model.encoder.encode(changed, np.array([3])))
    np.testing.assert_array_equal(model.dynamics.forecast(original, 12), model.dynamics.forecast(model.encoder.encode(changed, np.array([3])), 12))
    # Readout and probe parameters stored in native units reproduce existing fits.
    stored = runner.fitted_record(model, probes)
    np.testing.assert_allclose(z @ np.array(stored['direct_readouts']['4']['matrix']).T+stored['direct_readouts']['4']['intercept'], before['rrr_direct'][4])
    raw_x = causal_windows(y).reshape(5, 85, 12)
    matrix, offset = native_affine(probes['raw'])
    np.testing.assert_allclose(raw_x @ matrix.T+offset, probes['raw'].predict(raw_x), atol=1e-12)
    # Encoded supervised targets must align with the same training origins.
    prediction = probes['rrr'].predict(z)
    labels_at_origins = labels[:, ORIGINS]
    expected_rmse = np.sqrt(np.mean((prediction-labels_at_origins)**2, axis=(0, 1)))
    refs = runner.fixed_references(SimpleNamespace(observations=y, evaluation_only_states=labels))
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=labels), model, probes, refs)
    for j, state in enumerate(('fundamental', 'liquidity')):
        assert report['state_inference']['rrr'][state]['rmse_state_units'] == pytest.approx(expected_rmse[j])
    for h in (1, 4, 12):
        assert report['conditional_spread_response_rmse_bp']['recursive'][str(h)] == pytest.approx(np.sqrt(np.mean(errors['recursive'][h]**2)))


def test_gate_thresholds_stability_modes_and_nonfinite_handling():
    full_state, full_cond = np.array([.2, .3]), np.array([3., 4., 3.])
    def gate(F=np.diag([.5, .95]), state=full_state*1.25, cond=full_cond*1.25):
        return retention_gate(state, full_state, cond, full_cond, F)
    assert gate()['passed']
    assert gate(F=np.diag([.6, .98]))['passed']
    assert not gate(F=np.diag([.600001, .95]))['passed']
    assert not gate(F=np.diag([.5, .980001]))['passed']
    assert not gate(F=np.diag([.5, 1.]))['passed']
    assert not gate(F=np.diag([-.5, .95]))['passed']
    assert not gate(F=np.array([[.5, -1], [1, .5]]))['passed']
    assert not gate(state=[.251, .3])['passed']
    assert not gate(cond=[3., 4., 3.751])['passed']
    for F in (np.diag([np.nan, .95]), np.diag([np.inf, .95])):
        assert not gate(F=F)['available'] and not gate(F=F)['passed']
    assert not gate(cond=[np.nan, 4., 3.])['passed']
    assert comparative_signal([.05, .05, -.1])['passed']
    assert not comparative_signal([.049999, .1, -.1])['passed']
    assert comparative_signal([.1, np.nan, .1])['passed'] is None
    with pytest.raises(ValueError, match='Nonfinite'):
        fit_budget(np.full((5, 100, 3), np.nan))


def test_bootstrap_same_histories_all_roots_and_median_within_each_draw():
    rng = np.random.default_rng(507)
    a, b = rng.normal(size=(2, 3, 75, 85))
    # Heterogeneous root/history weights ensure median cannot be moved outside draws.
    a *= np.linspace(.5, 2, 75)[None, :, None]
    b *= np.array([.8, 1.1, 1.4])[:, None, None]
    actual = paired_training_root_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(116))
    values = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        reductions = [1-np.sqrt(np.mean(a[root, idx]**2))/np.sqrt(np.mean(b[root, idx]**2)) for root in range(3)]
        values.append(np.median(reductions))
    np.testing.assert_allclose(actual['percentile_95_interval'], np.percentile(values, [2.5, 97.5]))
    assert paired_training_root_bootstrap(a, a)['percentile_95_interval'] == [0., 0.]
    with pytest.raises(ValueError):
        paired_training_root_bootstrap(a[:2], b[:2])
    a[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        paired_training_root_bootstrap(a, b)


def test_failed_configuration_gates_and_aggregate_do_not_omit_roots(monkeypatch):
    runner = runner_module(monkeypatch)
    configs = {f'{root}/{budget}': {'fit_status': 'failed', 'test': {'metrics': None}} for root in TRAIN_ROOTS for budget in BUDGETS}
    result = runner.decisions(configs)
    assert not result['primary_data_scarcity_signal']
    assert result['n20_passing_roots'] == 0
    assert result['separate_n20_comparative_signal']['passed'] is None
    assert not runner.split_summary(configs, 'test')['20']['metrics']['available']
    # Spectrum includes eigenvalue dicts and undefined half-lives; summarizing must survive these.
    summary = runner.median_range([{'modes': [{'real': .5, 'half_life': None}]}]*3)
    assert summary['modes'][0]['real']['median'] == .5
    assert not summary['modes'][0]['half_life']['available']
    assert runner.median_range([1., 2., 3.]) == {'median': 2., 'min': 1., 'max': 3.}


@pytest.mark.parametrize('fail_one_fit', [False, True])
def test_runner_lifecycle_freezes_all_validation_before_mock_test(monkeypatch, tmp_path, fail_one_fit):
    runner = runner_module(monkeypatch)
    result_path = tmp_path/'result.json'
    monkeypatch.setattr(runner, 'RESULT', result_path)
    monkeypatch.setattr(runner.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-commit')
    import json
    events = []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed == 115:
            saved = json.loads(result_path.read_text())
            assert saved['all_fits_and_validation_frozen_before_test']
            assert 'inspected' in saved['test_root_status']
            assert len(saved['configurations']) == 12
            assert sum(c['validation']['status'] == 'complete' for c in saved['configurations'].values()) == 12-int(fail_one_fit)
        # This is a stub: no simulator or fresh research data are generated.
        return SimpleNamespace(observations=np.zeros((n, t, 3)), evaluation_only_states=np.zeros((n, t, 2)))
    monkeypatch.setattr(runner, 'generate_histories', generate)
    calls = []
    fake_model = SimpleNamespace(dynamics=SimpleNamespace(F=np.diag([.5, .95])))
    def fit(y):
        calls.append(len(y))
        if fail_one_fit and len(calls) == 2:
            raise ValueError('toy nonfinite fit failure; no replacement')
        return fake_model
    monkeypatch.setattr(runner, 'fit_budget', fit)
    monkeypatch.setattr(runner, 'fit_probes', lambda *a: {})
    monkeypatch.setattr(runner, 'fitted_record', lambda *a: {'dynamics': {'F': [[.5, 0], [0, .95]]}})
    monkeypatch.setattr(runner, 'fixed_references', lambda h: {})
    def evaluation(h, *args):
        metrics = {'state_inference': {'rrr': {s: {'rmse_state_units': .2} for s in runner.STATES}},
                   'conditional_spread_response_rmse_bp': {'recursive': {str(h): 3. for h in (1, 4, 12)}},
                   'conditional_contrasts': {'linear_ols': {'12': {'relative_reduction': .06}}},
                   'exp004_feasibility': {'primary_signal': True}}
        return metrics, {name: {12: np.ones((75, 85))} for name in ('recursive', 'linear_ols')}
    monkeypatch.setattr(runner, 'evaluate', evaluation)
    runner.run()
    saved = json.loads(result_path.read_text())
    assert events == [102, 112, 113, 114, 115]
    assert calls == [5, 20, 50, 350]*3
    assert saved['decisions']['primary_data_scarcity_signal']
    assert saved['decisions']['n20_passing_roots'] == 3-int(fail_one_fit)
    assert saved['n20_comparative_bootstrap']['available'] is (not fail_one_fit)
    if fail_one_fit:
        assert saved['decisions']['separate_n20_comparative_signal']['passed'] is None
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        runner.run()
    assert events == [102, 112, 113, 114, 115]

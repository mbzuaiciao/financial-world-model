"""EXP-011 toy tests; research generation is stubbed, never simulate root134."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_small_budget_moments', 'scripts/run_small_budget_moments.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_subset_only_fit_frozen_parity_and_training_covariance(monkeypatch):
    r = runner_module(monkeypatch)
    y = np.random.default_rng(1011).normal(size=(20, 100, 3))+[100, 0, 0]
    snapshots = []
    record = {}
    original_fit, original_cov = r.fit_budget, r.residual_diagnostics
    fits, covariance_inputs = [], []
    def fit(observations):
        assert observations is y and observations.shape == (20, 100, 3)
        fits.append(1)
        return original_fit(observations)
    def covariance(z, quadratic):
        assert snapshots[-1]['mean_arrays_read_only_before_covariance']
        assert not quadratic.matrix.flags.writeable
        covariance_inputs.append(z.copy())
        return original_cov(z, quadratic)
    monkeypatch.setattr(r, 'fit_budget', fit)
    monkeypatch.setattr(r, 'residual_diagnostics', covariance)
    model, q, V = r.fit_configuration(y, record, lambda: snapshots.append(copy.deepcopy(record)))
    assert fits == [1] and len(covariance_inputs) == 1
    np.testing.assert_allclose(model.encoder.channel_mean, y.mean(axis=(0, 1)))
    z = model.encoder.encode(y)
    np.testing.assert_array_equal(covariance_inputs[0], z)
    residual = (z[:, 1:]-q.step(z[:, :-1])).reshape(-1, 2)
    centered = residual-residual.mean(axis=0)
    np.testing.assert_allclose(V, centered.T @ centered/1680)
    assert record['training_residual_diagnostics']['rows'] == 1680
    for obj in (model.encoder, model.rrr, model.dynamics, q, *model.direct.values(), *model.raw.values()):
        assert all(not a.flags.writeable for a in vars(obj).values() if isinstance(a, np.ndarray))
    assert not V.flags.writeable
    predictions, diag = r.predict(y, model, q, V)
    assert diag['h1_parity'] and diag['first_latent_transition_mean_parity'] and diag['first_latent_covariance_equals_V']
    np.testing.assert_array_equal(predictions['recursive'][1], predictions['gaussian_closure'][1])
    assert r.parameter_hash(r.mean_parameters(model, q)) == record['frozen_mean_parameter_sha256']
    # Different held-out values/labels cannot enter fit_configuration: only observations are accepted.
    assert list(__import__('inspect').signature(r.fit_configuration).parameters) == ['observations', 'record', 'save']
    changed = copy.deepcopy(record['parameters'])
    changed['quadratic_transition']['matrix'][0][0] += .001
    assert r.parameter_hash(changed) != record['frozen_mean_parameter_sha256']


def test_bootstrap_shared_histories_and_within_draw_median(monkeypatch):
    r = runner_module(monkeypatch)
    rng = np.random.default_rng(1012)
    a, b = rng.normal(size=(2, 3, 75, 85))
    a *= np.linspace(.3, 2, 75)[None, :, None]
    actual = r.practical_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(135))
    medians = []
    for _ in range(2000):
        indices = rng.integers(0, 75, 75)
        ratios = [1-np.sqrt(np.mean(a[j, indices]**2)/np.mean(b[j, indices]**2)) for j in range(3)]
        medians.append(np.median(ratios))
    np.testing.assert_allclose(actual['percentile_95_interval'], np.quantile(medians, [.025, .975]), atol=1e-15)
    expected = np.median(1-np.sqrt(np.mean(a*a, axis=(1, 2))/np.mean(b*b, axis=(1, 2))))
    assert actual['median_relative_reduction'] == pytest.approx(expected)
    assert r.practical_bootstrap(a*1e200, b*1e200)['median_relative_reduction'] == pytest.approx(expected)
    assert r.practical_bootstrap(a, a)['percentile_95_interval'] == [0, 0]
    with pytest.raises(ValueError):
        r.practical_bootstrap(a[:2], b[:2])
    with pytest.raises(ValueError):
        r.practical_bootstrap(a, np.zeros_like(b))
    b[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        r.practical_bootstrap(a, b)


def test_aggregate_separate_thresholds_and_no_failure_omission(monkeypatch):
    r = runner_module(monkeypatch)
    def record(closure, point, affine):
        gate = r.decisions(closure, point, affine, True)
        scores = {m: {str(h): float(x) for h, x in zip((1, 4, 12), values)} for m, values in
                  zip(r.METHODS, (closure, point, affine, affine, affine))}
        return {'decisions': gate, 'test': {'conditional_spread_rmse_bp': scores}}
    practical = record([1, 1.05, .95], [1, 1, 1], [1, 1, 1])
    mechanical = record([1, 1.05, .75], [1, 1, 1], [1, 1, .5])
    configs = [practical, copy.deepcopy(practical), mechanical]
    result = r.aggregate(configs, 'test')
    assert result['decisions']['practical']['passed'] and not result['decisions']['mechanistic']['passed']
    assert result['conditional_spread_rmse_bp']['gaussian_closure']['12']['median'] == .95
    configs = [practical, mechanical, {}]
    result = r.aggregate(configs, 'test')
    assert not result['decisions']['practical']['passed'] and not result['decisions']['mechanistic']['passed']
    assert not result['conditional_spread_rmse_bp']['gaussian_closure']['12']['available']
    assert not result['closure_to_reference_ratios']['recursive']['12']['available']
    assert not r.decisions([1, 1.05001, .75], [1]*3, [1]*3, True)['mechanistic']['passed']


@pytest.mark.parametrize('failure', [None, 'fit', 'covariance', 'validation', 'test', 'propagation', 'mutation'])
def test_all_roots_continue_validation_before_test_and_refusal(monkeypatch, tmp_path, failure):
    r = runner_module(monkeypatch)
    path = tmp_path/'record.json'
    monkeypatch.setattr(r, 'RESULT', path)
    monkeypatch.setattr(r.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(r.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze' if 'rev-parse' in cmd else 'AGENTS.md')
    events, fits, covariances = [], [], []
    def generate(n, t, *, seed):
        events.append(seed)
        if seed == 134:
            saved = json.loads(path.read_text())
            assert saved['validation_persisted_before_test'] and 'inspected' in saved['test_root_status']
            assert len(saved['configurations']) == 3
            for c in saved['configurations']:
                assert 'validation' in c or c['failures']
        return SimpleNamespace(observations=np.full((n, t, 3), seed, dtype=float))
    monkeypatch.setattr(r, 'generate_histories', generate)
    def fit(y):
        seed = int(y[0, 0, 0]); fits.append(seed)
        if failure == 'fit' and seed == 131:
            raise ValueError('toy failed fit')
        return SimpleNamespace(seed=seed, encoder=SimpleNamespace(encode=lambda obs: np.full((len(obs), 85, 2), seed)))
    monkeypatch.setattr(r, 'fit_budget', fit)
    monkeypatch.setattr(r.QuadraticTransition, 'fit', lambda z: SimpleNamespace(seed=int(z[0, 0, 0])))
    monkeypatch.setattr(r, 'mean_parameters', lambda m, q: {'seed': m.seed})
    monkeypatch.setattr(r, 'freeze_arrays', lambda *args: None)
    def covariance(z, q):
        saved = json.loads(path.read_text())['configurations'][-1]
        assert saved['mean_arrays_read_only_before_covariance'] and saved['frozen_mean_parameter_sha256']
        covariances.append(q.seed)
        if failure == 'covariance' and q.seed == 131:
            raise ValueError('toy invalid covariance')
        return np.eye(2), {'rows': 1680}
    monkeypatch.setattr(r, 'residual_diagnostics', covariance)
    monkeypatch.setattr(r, 'predict', lambda y, m, *args: ({}, {'all_forecasts_finite': not (failure == 'propagation' and m.seed == 131)}))
    def evaluate(histories, m, *args):
        split = int(histories.observations[0, 0, 0])
        if failure == 'validation' and split == 126 and m.seed == 131 or failure == 'test' and split == 134 and m.seed == 131:
            raise ValueError('toy scoring failure')
        if failure == 'mutation' and split == 134 and m.seed == 131:
            m.seed = 999
        conditional = {k: {str(h): value for h in (1, 4, 12)} for k, value in
                       zip(r.METHODS, (.7, 1., 1., 1., 1.))}
        return {'prediction_diagnostics': {'all_forecasts_finite': True}, 'conditional_spread_rmse_bp': conditional}, {
            k: {12: np.full((75, 85), value)} for k, value in zip(r.METHODS, (.7, 1., 1., 1., 1.))}
    monkeypatch.setattr(r, 'evaluate', evaluate)
    r.run()
    saved = json.loads(path.read_text())
    assert events == [126, 131, 132, 133, 134] and fits == [131, 132, 133]
    assert covariances == ([132, 133] if failure == 'fit' else [131, 132, 133])
    assert saved['test_summary']['decisions']['practical']['passing_roots'] == (3 if failure is None else 2)
    assert saved['test_summary']['decisions']['practical']['passed']
    assert saved['h12_practical_bootstrap']['available'] == (failure is None)
    assert len(saved['configurations']) == 3
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        r.run()
    assert len(events) == 5


def test_dirty_and_fatal_failure_are_retained(monkeypatch, tmp_path):
    r = runner_module(monkeypatch)
    path = tmp_path/'record.json'
    monkeypatch.setattr(r, 'RESULT', path)
    monkeypatch.setattr(r.subprocess, 'check_output', lambda *args, **kw: ' M toy.py')
    with pytest.raises(SystemExit, match='Commit EXP-011'):
        r.run()
    assert not path.exists()
    monkeypatch.setattr(r.platform, 'platform', lambda: 'toy-platform')
    monkeypatch.setattr(r.subprocess, 'check_output', lambda cmd, **kw: '' if 'status' in cmd else 'toy-freeze' if 'rev-parse' in cmd else 'AGENTS.md')
    def fatal(*args, **kwargs):
        raise RuntimeError('toy fatal simulation failure')
    monkeypatch.setattr(r, 'generate_histories', fatal)
    with pytest.raises(RuntimeError):
        r.run()
    assert json.loads(path.read_text())['status'] == 'failed; retained without rerun'
    with pytest.raises(SystemExit, match='Refusing to overwrite'):
        r.run()

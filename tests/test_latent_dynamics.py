"""Toy correctness checks only; never generate fresh test root 110."""
import json
from pathlib import Path

import numpy as np
import pytest

from financial_world_model.baselines import ORIGINS, fit_affine_ols
from financial_world_model.latent_dynamics import (
    FrozenRRR, LatentDynamics, adjacent_pairs, decision, native_affine,
    paired_bootstrap, residual_diagnostics, spectrum,
)
from financial_world_model.jepa import ChannelScaler, context_features
from financial_world_model.reduced_rank import ReducedRank2
from financial_world_model.simulator import generate_histories


def test_native_coefficients_and_intercept():
    x = np.array([[10, 2], [30, -4], [-5, 8], [18, 9]], dtype=float)
    matrix, intercept = np.array([[.7, -.2], [.4, .6], [-2, 3]]), np.array([2, -4, 100])
    fit = fit_affine_ols(x, x @ matrix.T+intercept)
    actual, offset = native_affine(fit)
    np.testing.assert_allclose(actual, matrix, atol=1e-13)
    np.testing.assert_allclose(offset, intercept, atol=1e-13)


def test_recurrence_and_h1_equality():
    model = LatentDynamics(np.array([[.7, .2], [-.1, .4]]), np.array([.1, -.3]),
                           np.array([[30, 20], [1, .2], [.2, 1]]), np.array([100, 0, 0]))
    z = np.array([[[1., 2.], [-2., 1.]]])
    for h in (1, 4, 12):
        expected = []
        for start in z[0]:
            a, b = start
            for _ in range(h-1):
                a, b = .7*a+.2*b+.1, -.1*a+.4*b-.3
            expected.append([30*a+20*b+100, a+.2*b, .2*a+b])
        np.testing.assert_allclose(model.forecast(z, h)[0], expected)
    rng = np.random.default_rng(9)
    z = rng.normal(size=(2, 85, 2))
    y = rng.normal(size=(2, 100, 3))
    fitted, readout = LatentDynamics.fit(z, y)
    np.testing.assert_allclose(fitted.forecast(z, 1), readout.predict(z), atol=1e-14)
    with pytest.raises(ValueError):
        model.rollout(z, -1)


def test_pairs_do_not_cross_histories_and_residual_lags():
    z = np.arange(2*85*2, dtype=float).reshape(2, 85, 2)
    x, y = adjacent_pairs(z)
    np.testing.assert_array_equal(x[83], z[0, 83])
    np.testing.assert_array_equal(y[83], z[0, 84])
    np.testing.assert_array_equal(x[84], z[1, 0])
    model = LatentDynamics(np.zeros((2, 2)), np.zeros(2), np.zeros((3, 2)), np.zeros(3))
    report = residual_diagnostics(z, model)
    assert report['lag_pairs_per_history'] == 83
    a, b = z[:, 1:-1, 0].ravel(), z[:, 2:, 0].ravel()
    assert report['lag_one_autocorrelation_per_coordinate'][0] == pytest.approx(np.corrcoef(a, b)[0, 1])


def test_frozen_rrr_parity_scaling_causal_boundaries():
    record = json.loads(Path('docs/exp-003-results.json').read_text())
    train = generate_histories(350, 100, seed=101).observations
    frozen = FrozenRRR.from_record(record, train)
    f = record['rrr_fits']['rrr_four_week']
    # Construct the prior representation from stored coefficients; never refit it.
    prior = ReducedRank2(*(np.array(f[k]) for k in ('x_mean', 'y_mean', 'encoder', 'decoder', 'embedding_train_sd', 'fitted_output_singular_values')), f['unconstrained_train_sse'])
    np.testing.assert_array_equal(frozen.encode(train), prior.encode(context_features(train, ChannelScaler.fit(train))))
    y = train[:1].copy()
    original = frozen.encode(y, np.array([3, 87]))
    y[:, 88:] += 10000
    np.testing.assert_array_equal(frozen.encode(y, np.array([3, 87])), original)
    np.testing.assert_array_equal(frozen.encode(y, np.array([3])), frozen.encode(y[:, :4], np.array([3])))
    assert frozen.encode(y, ORIGINS+12).shape == (1, 85, 2)
    # Forecast accepts only current encodings, so evaluation future targets cannot enter rollout.
    model = LatentDynamics(np.eye(2)*.9, np.zeros(2), np.ones((3, 2)), np.zeros(3))
    np.testing.assert_array_equal(model.forecast(original, 12), model.forecast(frozen.encode(y, np.array([3, 87])), 12))
    with pytest.raises(ValueError):
        frozen.encode(y, np.array([2]))
    with pytest.raises(ValueError):
        FrozenRRR.from_record(record, train+1)


def test_spectrum_and_decision_boundaries():
    s = spectrum(np.diag([.5, .95]))
    assert s['stable'] and s['two_positive_real_eigenvalues']
    assert s['sorted_positive_real_differences_from_0_50_0_95'] == [0., 0.]
    assert s['eigenvalues'][0]['half_life_weeks'] == 1
    assert decision(s, {'4': 1.25, '12': 1.25})['primary_signal']
    assert not decision(s, {'4': 1.25001, '12': 1.})['primary_signal']
    for F in (np.diag([1., -.5]), np.array([[0., -1.1], [1.1, 0.]])):
        s = spectrum(F)
        assert not s['stable'] and not s['two_positive_real_eigenvalues']
        assert s['sorted_positive_real_differences_from_0_50_0_95'] is None
        assert all(v['half_life_weeks'] is None for v in s['eigenvalues'])
        assert not decision(s, {'4': 1., '12': 1.})['primary_signal']


def test_paired_bootstrap_independent_whole_history_calculation():
    a = np.arange(1, 76, dtype=float)[:, None]*np.ones((75, 85))
    b = np.flip(a, axis=0)+20
    result = paired_bootstrap(a, b)
    rng = np.random.Generator(np.random.PCG64(111))
    draws = []
    for _ in range(2000):
        idx = rng.integers(0, 75, 75)
        draws.append(np.sqrt(np.mean(a[idx]**2))/np.sqrt(np.mean(b[idx]**2))-1)
    np.testing.assert_allclose(result['percentile_95_interval'], np.percentile(draws, [2.5, 97.5]))
    assert paired_bootstrap(a, a)['percentile_95_interval'] == [0., 0.]
    with pytest.raises(ValueError):
        paired_bootstrap(a[:2], b[:2])


def test_runner_evaluation_and_overwrite_guard(monkeypatch, tmp_path):
    import importlib.util
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('run_latent_dynamics', Path('scripts/run_latent_dynamics.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    rng = np.random.default_rng(45)
    y = rng.normal(size=(2, 100, 3))
    encoder = FrozenRRR(np.zeros(3), np.ones(3), np.zeros(12), rng.normal(size=(12, 2)), np.ones(2))
    z = encoder.encode(y)
    model, one = LatentDynamics.fit(z, y)
    direct = {1: one, **{h: fit_affine_ols(z.reshape(-1, 2), y[:, ORIGINS+h].reshape(-1, 3)) for h in (4, 12)}}
    raw = runner.fit_linear_forecasters(y)
    report, errors = runner.evaluate(SimpleNamespace(observations=y, evaluation_only_states=rng.normal(size=(2, 100, 2))), encoder, model, direct, raw)
    assert report['h1_equals_direct']
    for h in (1, 4, 12):
        assert report['conditional_recursive_to_direct_ratios'][str(h)] == pytest.approx(
            np.sqrt(np.mean(errors['recursive'][h]**2)/np.mean(errors['rrr_direct'][h]**2)))
        expected = np.sqrt(np.mean((model.rollout(z, h)-encoder.encode(y, ORIGINS+h))**2, axis=(0, 1)))
        np.testing.assert_allclose(report['latent_rollout_rmse_per_coordinate'][str(h)], expected)
    result = tmp_path/'existing.json'
    result.write_text('preserve')
    monkeypatch.setattr(runner, 'RESULT', result)
    monkeypatch.setattr(runner, 'generate_histories', lambda *a, **k: pytest.fail('Overwrite must stop before data generation'))
    with pytest.raises(SystemExit, match='Refusing overwrite'):
        runner.run()
    assert result.read_text() == 'preserve'

"""Independent numerical/alignment checks, without benchmark test evaluation."""

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

import financial_world_model.baselines as baselines
from financial_world_model.baselines import (
    HORIZONS, ORIGINS, causal_windows, fit_affine_ols, fit_linear_forecasters,
    kalman_filter, kalman_forecast, kalman_predict, kalman_update, predict_forecasters,
)
from financial_world_model.simulator import A, C, H, Q, R, Histories


def load_runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_baselines.py"
    spec = importlib.util.spec_from_file_location("run_baselines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scalar_and_diagonal_conditioning_cases():
    mean, cov = kalman_update(np.array([0.0]), np.array([[1.0]]), np.array([2.0]),
                              np.array([[1.0]]), np.array([[1.0]]), np.array([0.0]))
    np.testing.assert_allclose(mean, [1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cov, [[0.5]], rtol=0, atol=1e-15)
    predicted, prior = kalman_predict(mean, cov, np.array([[0.5]]), np.array([[0.75]]))
    np.testing.assert_allclose(predicted, [.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(prior, [[.875]], rtol=0, atol=1e-15)
    mean, cov = kalman_update(np.zeros(2), np.diag([2., 3.]), np.array([2., 4.]),
                              np.eye(2), np.diag([2., 1.]), np.zeros(2))
    np.testing.assert_allclose(mean, [1, 3], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cov, np.diag([1, .75]), rtol=0, atol=1e-15)


def test_first_observation_updates_before_prediction(monkeypatch):
    events = []
    original_update, original_predict = baselines.kalman_update, baselines.kalman_predict

    def update(*args):
        events.append("update")
        if len(events) == 1:
            np.testing.assert_array_equal(args[0], np.zeros(2))
            np.testing.assert_array_equal(args[1], np.eye(2))
        return original_update(*args)

    def predict(*args):
        events.append("predict")
        return original_predict(*args)

    monkeypatch.setattr(baselines, "kalman_update", update)
    monkeypatch.setattr(baselines, "kalman_predict", predict)
    kalman_filter(np.tile([130, 1, .2], (4, 1)))
    assert events == ["update", "predict", "update", "predict", "update", "predict", "update"]


def test_prior_and_posterior_covariances_are_symmetric_psd():
    mean, covariance = np.zeros(2), np.eye(2)
    for step in range(4):
        if step:
            mean, covariance = kalman_predict(mean, covariance, A, Q)
        np.testing.assert_allclose(covariance, covariance.T, rtol=0, atol=1e-14)
        assert np.linalg.eigvalsh(covariance).min() >= -1e-12
        mean, covariance = kalman_update(mean, covariance, np.array([110, .1, .2]), H, R, C)
        np.testing.assert_allclose(covariance, covariance.T, rtol=0, atol=1e-14)
        assert np.linalg.eigvalsh(covariance).min() >= -1e-12


def test_four_observation_filter_matches_independent_batch_gaussian():
    # Construct the joint Gaussian from independent q0/innovation/noise blocks;
    # condition q3 on the stacked 12 observations without recursive filtering.
    transition = np.diag([.95, .5])
    measurement = np.array([[30., 30.], [1., .2], [.2, 1.]])
    latent_map = np.zeros((8, 8))
    independent_covariance = np.zeros((8, 8))
    for t in range(4):
        independent_covariance[2*t:2*t+2, 2*t:2*t+2] = np.eye(2) if t == 0 else np.diag([.0975, .75])
        for s in range(t + 1):
            latent_map[2*t:2*t+2, 2*s:2*s+2] = np.linalg.matrix_power(transition, t - s)
    stacked_measurement = np.kron(np.eye(4), measurement) @ latent_map
    observation_covariance = (stacked_measurement @ independent_covariance @ stacked_measurement.T
                              + np.kron(np.eye(4), np.diag([9., .0625, .0625])))
    final_map = latent_map[-2:]
    cross_covariance = final_map @ independent_covariance @ stacked_measurement.T
    window = np.array([[120, .4, .3], [115, .5, .2], [130, .8, .1], [119, .2, .6]])
    batch_mean = cross_covariance @ np.linalg.solve(
        observation_covariance, window.ravel() - np.tile([100, 0, 0], 4))
    batch_covariance = (final_map @ independent_covariance @ final_map.T
                        - cross_covariance @ np.linalg.solve(observation_covariance, cross_covariance.T))
    actual_mean, actual_covariance = kalman_filter(window)
    np.testing.assert_allclose(actual_mean, batch_mean, rtol=0, atol=1e-9)
    np.testing.assert_allclose(actual_covariance, batch_covariance, rtol=0, atol=1e-9)


def test_ols_known_affine_toy_and_train_only_scaling():
    i = np.arange(6.)
    features = np.column_stack([i, i**2, np.full(6, 7.)])
    coefficients = np.array([[2., -1.], [.3, 4.], [0., 0.]])
    targets = features @ coefficients + [3., 5.]
    model = fit_affine_ols(features, targets)
    assert model.scale[-1] == 1
    mean_before, scale_before = model.mean.copy(), model.scale.copy()
    unseen = np.array([[7., 49., 7.], [8., 64., 7.]])
    np.testing.assert_allclose(model.predict(unseen), unseen @ coefficients + [3., 5.], atol=1e-11)
    np.testing.assert_array_equal(model.mean, mean_before)
    np.testing.assert_array_equal(model.scale, scale_before)
    np.testing.assert_array_equal(model.mean, features.mean(axis=0))


def test_exact_window_alignment_no_cross_history_or_split_mix():
    observations = np.array([[[1000*n + 10*t + k for k in range(3)] for t in range(100)]
                             for n in range(2)], dtype=float)
    windows = causal_windows(observations)
    assert windows.shape == (2, 85, 4, 3)
    assert ORIGINS.tolist() == list(range(3, 88))
    for n in range(2):
        for origin_index, t in enumerate(ORIGINS):
            np.testing.assert_array_equal(windows[n, origin_index], observations[n, t-3:t+1])
            for h in HORIZONS:
                np.testing.assert_array_equal(observations[:, ORIGINS + h][n, origin_index], observations[n, t+h])
    independent_split = observations + 10_000
    np.testing.assert_array_equal(causal_windows(independent_split), windows + 10_000)
    assert not np.shares_memory(windows, observations)


def test_forecasts_and_filtered_states_ignore_future_observations_and_hidden_labels():
    rng = np.random.Generator(np.random.PCG64(201))
    observations = rng.normal(size=(3, 100, 3))
    histories = Histories(observations, rng.normal(size=(3, 100, 2)))
    models = fit_linear_forecasters(histories.observations)
    predictions, means, _ = predict_forecasters(histories.observations, models)
    changed_future = observations.copy()
    changed_future[:, 4:] += 1000
    other_predictions, other_means, _ = predict_forecasters(changed_future, models)
    np.testing.assert_array_equal(means[:, 0], other_means[:, 0])
    for name in predictions:
        for h in HORIZONS:
            np.testing.assert_array_equal(predictions[name][h][:, 0], other_predictions[name][h][:, 0])
    histories.evaluation_only_states[:] = np.nan
    refit = fit_linear_forecasters(histories.observations)
    refitted_predictions, refitted_means, _ = predict_forecasters(histories.observations, refit)
    np.testing.assert_array_equal(means, refitted_means)
    for name in predictions:
        for h in HORIZONS:
            np.testing.assert_array_equal(predictions[name][h], refitted_predictions[name][h])
    assert list(inspect.signature(fit_linear_forecasters).parameters) == ["observations"]
    assert list(inspect.signature(predict_forecasters).parameters) == ["observations", "linear_models"]


@pytest.mark.parametrize("horizon", HORIZONS)
def test_multi_step_forecasts_against_scalar_recurrence(horizon):
    states = np.array([[1., 0.], [0., 1.], [.2, -.3]])
    expected_states = states.copy()
    for _ in range(horizon):
        expected_states[:, 0] *= .95
        expected_states[:, 1] *= .5
    f, liquidity = expected_states.T
    expected = np.column_stack([100 + 30*f + 30*liquidity, f + .2*liquidity, .2*f + liquidity])
    np.testing.assert_allclose(kalman_forecast(states, horizon), expected, rtol=0, atol=1e-12)


def test_relative_discrimination_margin_ties_and_state_scores():
    runner = load_runner()
    truth = np.array([[[1., 0.], [0., 1.], [.1, 0.], [2., 0.], [0., 2.]]])
    perfect = runner.state_metrics(truth, truth)
    assert all(v["r_squared"] == 1 and v["rmse_state_units"] == 0 for v in perfect.values())
    tied = runner.discrimination(np.zeros_like(truth), truth)
    assert tied["fundamental_count"] == tied["liquidity_count"] == 2
    assert tied["subset_size"] == 4 and tied["balanced_accuracy"] == .5
    assert runner.discrimination(truth, truth)["balanced_accuracy"] == 1


def test_paired_bootstrap_against_independent_whole_history_loop():
    runner = load_runner()
    toy = np.random.Generator(np.random.PCG64(202))
    persistence, linear = toy.normal(size=(75, 85)), toy.normal(size=(75, 85)) * .8
    result = runner.paired_history_bootstrap(persistence, linear)
    rng = np.random.Generator(np.random.PCG64(106))
    relative = []
    for _ in range(2000):
        indices = rng.integers(0, 75, size=75)
        p, fitted = np.sqrt(np.mean(persistence[indices]**2)), np.sqrt(np.mean(linear[indices]**2))
        relative.append((p - fitted) / p)
    np.testing.assert_allclose(result["percentile_95_interval"], np.percentile(relative, [2.5, 97.5]),
                               rtol=0, atol=1e-15)


def test_runner_refuses_to_overwrite_inspected_test_record(tmp_path):
    runner = load_runner()
    runner.RESULT = tmp_path / "retained.json"
    runner.RESULT.write_text('{"test_root_status":"inspected"}')
    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        runner.run()
    assert runner.RESULT.read_text() == '{"test_root_status":"inspected"}'

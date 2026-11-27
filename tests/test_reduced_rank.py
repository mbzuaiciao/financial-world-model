"""Toy arrays and existing frozen checkpoint parity; never inspect root 108."""

import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from financial_world_model.jepa import ChannelScaler, context_features, encode_context
from financial_world_model.reduced_rank import ReducedRank2


ROOT = Path(__file__).resolve().parents[1]


def load_runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("run_reduced_rank", ROOT / "scripts/run_reduced_rank.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_rank_two_affine_matrix_solution_and_train_only_statistics():
    x = np.random.Generator(np.random.PCG64(401)).normal(size=(30, 3)) + [2., 3., 4.]
    b = np.array([[2., 0., 0.], [0., 1., 0.], [2., 1., 0.]])
    y = x @ b + [10., 20., 30.]
    model = ReducedRank2.fit(x, y)
    np.testing.assert_allclose(model.predict_target(x), y, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.encoder @ model.decoder, b, rtol=0, atol=1e-12)
    assert np.linalg.matrix_rank(model.encoder @ model.decoder) == 2
    assert model.encoder.dtype == np.float64
    np.testing.assert_array_equal(model.x_mean, x.mean(axis=0))
    np.testing.assert_array_equal(model.y_mean, y.mean(axis=0))
    np.testing.assert_allclose(model.encode(x).std(axis=0, ddof=0), 1, atol=1e-14)
    snapshot = (model.x_mean.copy(), model.y_mean.copy(), model.embedding_scale.copy())
    model.encode(x + 10000)
    model.predict_target(x - 10000)
    for before, after in zip(snapshot, (model.x_mean, model.y_mean, model.embedding_scale)):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(model.y_mean + (model.encode(x) * model.embedding_scale) @ model.decoder,
                               model.predict_target(x), atol=1e-13)


def test_fitted_output_optimum_is_not_coefficient_truncation():
    # Orthonormal centered Q; fitted-output singular values are exactly 10,3,2.
    q = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]]) / 2
    x = q @ np.diag([10., 1., 1.])
    b = np.diag([1., 2., 3.])
    y = x @ b
    model = ReducedRank2.fit(x, y)
    np.testing.assert_allclose(model.fitted_output_singular_values, [10, 3, 2], atol=1e-12)
    np.testing.assert_allclose(model.encoder @ model.decoder, np.diag([1, 0, 3]), atol=1e-12)
    assert model.unconstrained_train_sse < 1e-25
    assert model.objective(x, y)["sum_squared_residuals"] == pytest.approx(4, abs=1e-12)
    # Truncating B itself selects its coefficient singular values 3 and 2 instead.
    wrong = np.diag([0, 2, 3])
    assert np.sum((y - x @ wrong)**2) == 100
    for row in model.decoder:
        assert row[np.argmax(np.abs(row))] > 0


def test_objective_decomposition_with_orthogonal_irreducible_residual():
    rng = np.random.Generator(np.random.PCG64(402))
    x, y = rng.normal(size=(40, 4)), rng.normal(size=(40, 3))
    model = ReducedRank2.fit(x, y)
    expected = model.unconstrained_train_sse + np.sum(model.fitted_output_singular_values[2:]**2)
    assert model.objective(x, y)["sum_squared_residuals"] == pytest.approx(expected, abs=1e-11)
    # Degenerate outputs retain a safe zero-SD guard without claiming rank two.
    degenerate = ReducedRank2.fit(x, np.full((40, 3), 7.))
    np.testing.assert_array_equal(degenerate.embedding_scale, [1, 1])
    np.testing.assert_array_equal(degenerate.encode(x), np.zeros((40, 2)))
    np.testing.assert_array_equal(degenerate.predict_target(x), np.full((40, 3), 7.))


def test_two_target_alignments_no_cross_history_or_future_context(monkeypatch):
    runner = load_runner(monkeypatch)
    y = np.array([[[1000*n + 10*t + k for k in range(3)] for t in range(100)]
                  for n in range(2)], dtype=float)
    scaler = ChannelScaler.fit(y)
    x = context_features(y, scaler)
    for weeks in (1, 4):
        target = runner.target_features(y, scaler, weeks).reshape(2, 85, weeks, 3)
        for n in range(2):
            for i, t in enumerate(range(3, 88)):
                np.testing.assert_array_equal(x[n, i].reshape(4, 3), scaler.transform(y[n, t-3:t+1]))
                np.testing.assert_array_equal(target[n, i], scaler.transform(y[n, t+1:t+1+weeks]))
        model = ReducedRank2.fit(x.reshape(-1, 12), target.reshape(-1, 3*weeks))
        changed = y.copy()
        changed[:, 4:] += 10000
        np.testing.assert_array_equal(model.encode(x)[:, 0], model.encode(context_features(changed, scaler))[:, 0])
    assert list(inspect.signature(ReducedRank2.fit).parameters) == ["features", "targets"]
    assert list(inspect.signature(runner.fit_forecast_readouts).parameters) == ["train_embeddings", "train_observations"]
    with pytest.raises(ValueError):
        runner.target_features(y, scaler, 2)


def test_existing_checkpoint_hash_scaler_parity_and_frozen_readouts(monkeypatch):
    runner = load_runner(monkeypatch)
    prior = json.loads((ROOT / "docs/exp-002-results.json").read_text())
    observations = np.random.Generator(np.random.PCG64(403)).normal(size=(2, 100, 3))
    for record in prior["training_runs"]:
        path = ROOT / record["checkpoint"]
        with np.load(path, allow_pickle=False) as archive:
            scaler = ChannelScaler(archive["channel_mean"].copy(), archive["channel_scale"].copy())
            x = torch.from_numpy(context_features(observations, scaler).reshape(-1, 12).astype(np.float32))
            # Independent direct network calculation using stored arrays, no training.
            expected = F.linear(F.gelu(F.linear(x, torch.from_numpy(archive['final__0.weight']),
                                                 torch.from_numpy(archive['final__0.bias']))),
                                torch.from_numpy(archive['final__2.weight']), torch.from_numpy(archive['final__2.bias']))
        before = path.read_bytes()
        encoder, stored, verification = runner.load_frozen_jepa(path, record["final_encoder_hash"], scaler)
        actual = encode_context(encoder, observations, stored)
        np.testing.assert_array_equal(actual.reshape(-1, 2), expected.numpy())
        assert verification["final_encoder_hash"] == record["final_encoder_hash"]
        assert all(not p.requires_grad for p in encoder.parameters())
        runner.fit_forecast_readouts(actual, observations)
        assert runner.weight_hash(encoder) == record["final_encoder_hash"]
        assert path.read_bytes() == before
        with pytest.raises(ValueError, match="scaler"):
            runner.load_frozen_jepa(path, record["final_encoder_hash"], ChannelScaler(scaler.mean + 1, scaler.scale))
        with pytest.raises(ValueError, match="hash"):
            runner.load_frozen_jepa(path, "wrong", scaler)


def test_paired_bootstrap_recomputes_each_seed_rmse_and_median_in_draw(monkeypatch):
    runner = load_runner(monkeypatch)
    rng = np.random.Generator(np.random.PCG64(404))
    rrr = rng.normal(size=(75, 85)) * .6
    jepa = rng.normal(size=(3, 75, 85)) * rng.uniform(.5, 2, size=(3, 75, 1))
    actual = runner.paired_liquidity_bootstrap(rrr, jepa)
    rng = np.random.Generator(np.random.PCG64(109))
    expected = []
    for _ in range(2000):
        indices = rng.integers(0, 75, size=75)
        reference = np.median(np.sqrt(np.mean(jepa[:, indices]**2, axis=(1, 2))))
        expected.append(1 - np.sqrt(np.mean(rrr[indices]**2)) / reference)
    np.testing.assert_allclose(actual["percentile_95_interval"], np.percentile(expected, [2.5, 97.5]),
                               rtol=0, atol=1e-14)


def toy_representation(state=.25, response=5., accuracy=.95, collapse=False):
    return {"state_inference_supervised_probe": {name: {"rmse_state_units": state}
                                                 for name in ("fundamental", "liquidity")},
            "conditional_spread_response_rmse_bp": {h: response for h in ("1", "4", "12")},
            "mechanism_discrimination": {"balanced_accuracy": accuracy},
            "embedding_diagnostics": {"flagged_near_collapse": collapse}}


def test_usefulness_comparative_and_secondary_boundaries(monkeypatch):
    runner = load_runner(monkeypatch)
    reps = {name: toy_representation() for name in ["rrr_four_week", "rrr_one_week", "pca_2", "jepa_201", "jepa_202", "jepa_203"]}
    references = {"state_inference": {"probe_four_observations_supervised": {
        name: {"rmse_state_units": .2} for name in ("fundamental", "liquidity")}},
        "conditional_spread_response_rmse_bp": {"linear_ols": {"12": 4.}}}
    test = {"representations": reps, "references": references}
    bootstrap = {"relative_liquidity_rmse_reduction_vs_median_jepa": .20, "interval_contains_zero": True}
    result = runner.comparisons(test, bootstrap)
    assert result["rrr_usefulness"]["rrr_four_week"]["useful"]
    assert result["primary_four_week_useful_and_reduction_at_least_20_percent"]
    assert result["improvement_uncertain_interval_contains_zero"]  # Independent uncertainty qualifier.
    reps["rrr_four_week"]["embedding_diagnostics"]["flagged_near_collapse"] = True
    assert not runner.comparisons(test, bootstrap)["primary_four_week_useful_and_reduction_at_least_20_percent"]
    assert runner.comparisons(test, bootstrap)["rrr_usefulness"]["rrr_one_week"]["useful"]
    bootstrap["relative_liquidity_rmse_reduction_vs_median_jepa"] = .1999
    reps["rrr_four_week"]["embedding_diagnostics"]["flagged_near_collapse"] = False
    assert not runner.comparisons(test, bootstrap)["primary_four_week_useful_and_reduction_at_least_20_percent"]


def test_retained_record_refuses_rerun(monkeypatch, tmp_path):
    runner = load_runner(monkeypatch)
    runner.RESULT = tmp_path / "retained.json"
    runner.RESULT.write_text('{"status":"started"}')
    with pytest.raises(SystemExit, match="Refusing"):
        runner.run()

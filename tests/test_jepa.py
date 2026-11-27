"""Toy/non-research checks only: no root 107 and no full JEPA training runs."""

from copy import deepcopy
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from financial_world_model.baselines import ORIGINS, fit_affine_ols
from financial_world_model.jepa import (
    BATCH_SIZE, EPOCHS, TRAINING_SEEDS, ChannelScaler, PCA2, TemporalJEPA,
    context_features, embedding_diagnostics, encode_context, latent_loss, regularizers,
    train_cpu, training_pairs,
)


def load_runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("run_jepa", scripts / "run_jepa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_observations():
    return np.array([[[1000*n + 10*t + k for k in range(3)] for t in range(100)]
                     for n in range(2)], dtype=float)


def test_training_context_target_alignment_nonoverlap_and_history_isolation():
    observations = toy_observations()
    scaler = ChannelScaler(np.zeros(3), np.ones(3))
    context, target = training_pairs(observations, scaler)
    context, target = context.reshape(2, 85, 4, 3), target.reshape(2, 85, 4, 3)
    for n in range(2):
        for i, t in enumerate(ORIGINS):
            np.testing.assert_array_equal(context[n, i], observations[n, t-3:t+1])
            np.testing.assert_array_equal(target[n, i], observations[n, t+1:t+5])
            assert not set(context[n, i, :, 0]) & set(target[n, i, :, 0])
    assert EPOCHS == 20 and BATCH_SIZE == 256 and TRAINING_SEEDS == (201, 202, 203)
    assert [len(range(start, min(start+256, 29750))) for start in range(0, 29750, 256)][-1] == 54


def test_channel_scaling_uses_all_training_observations_and_freezes():
    train = toy_observations()
    train[..., 2] = 7
    scaler = ChannelScaler.fit(train)
    np.testing.assert_array_equal(scaler.mean, train.mean(axis=(0, 1)))
    np.testing.assert_array_equal(scaler.scale[:2], train.std(axis=(0, 1), ddof=0)[:2])
    assert scaler.scale[2] == 1
    mean, scale = scaler.mean.copy(), scaler.scale.copy()
    scaler.transform(train + 10000)
    np.testing.assert_array_equal(scaler.mean, mean)
    np.testing.assert_array_equal(scaler.scale, scale)


def test_fixed_architecture_identical_target_and_parameter_counts():
    torch.manual_seed(301)
    model = TemporalJEPA()
    assert model.encoder[0].in_features == 12 and model.encoder[0].out_features == 32
    assert isinstance(model.encoder[1], torch.nn.GELU) and model.encoder[2].out_features == 2
    assert model.predictor[0].in_features == 2 and model.predictor[0].out_features == 32
    assert model.predictor[2].out_features == 2
    assert sum(p.numel() for p in model.encoder.parameters()) == 482
    assert sum(p.numel() for p in model.predictor.parameters()) == 162
    assert sum(p.numel() for p in model.parameters()) == 1126
    assert not any(p.requires_grad for p in model.target_encoder.parameters())
    for target, online in zip(model.target_encoder.parameters(), model.encoder.parameters()):
        torch.testing.assert_close(target, online, rtol=0, atol=0)


def test_stop_gradient_ema_and_matched_initial_control_on_one_toy_step():
    torch.manual_seed(302)
    model = TemporalJEPA()
    initial = deepcopy(model.encoder).eval().requires_grad_(False)
    initial_values = [p.clone() for p in initial.parameters()]
    old_target = [p.clone() for p in model.target_encoder.parameters()]
    context, target = torch.randn(8, 12, requires_grad=True), torch.randn(8, 12, requires_grad=True)
    optimizer = torch.optim.AdamW(list(model.encoder.parameters()) + list(model.predictor.parameters()),
                                 lr=.001, weight_decay=.0001, foreach=False)
    loss, components = latent_loss(model, context, target)
    assert all(torch.isfinite(value) for value in components.values())
    loss.backward()
    assert context.grad is not None and target.grad is None
    assert all(p.grad is None for p in model.target_encoder.parameters())
    optimizer.step()
    model.update_target()
    for old, online, updated in zip(old_target, model.encoder.parameters(), model.target_encoder.parameters()):
        torch.testing.assert_close(updated, .99 * old + .01 * online.detach(), rtol=0, atol=2e-7)
    for before, after in zip(initial_values, initial.parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_regularizer_formulas_and_collapse_response():
    collapsed = torch.zeros(4, 2)
    diverse = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    collapsed_var, collapsed_cov = regularizers(collapsed)
    diverse_var, diverse_cov = regularizers(diverse)
    torch.testing.assert_close(collapsed_var, torch.tensor(.99))
    assert diverse_var == 0 and diverse_cov == 0 and collapsed_cov == 0
    correlated = torch.tensor([[-1., -1.], [1., 1.]])
    _, penalty = regularizers(correlated)
    assert penalty == 4  # Each off-diagonal sample covariance is 2; (4+4)/2.
    with pytest.raises(ValueError):
        regularizers(torch.zeros(1, 2))


def test_frozen_context_inference_has_no_future_or_hidden_inputs_and_no_gradients(monkeypatch):
    runner = load_runner(monkeypatch)
    observations = toy_observations()
    scaler = ChannelScaler.fit(observations)
    torch.manual_seed(303)
    encoder = TemporalJEPA().encoder.eval().requires_grad_(False)
    before = runner.weight_hash(encoder)
    embeddings = encode_context(encoder, observations, scaler)
    changed = observations.copy()
    changed[:, 4:] += 9999
    np.testing.assert_array_equal(embeddings[:, 0], encode_context(encoder, changed, scaler)[:, 0])
    forecasts = runner.fit_forecast_readouts(embeddings, observations)
    labels = np.random.Generator(np.random.PCG64(304)).normal(size=(170, 2))
    fit_affine_ols(embeddings.reshape(-1, 2), labels)  # Supervised diagnostic, encoder frozen.
    assert runner.weight_hash(encoder) == before
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    for model in forecasts.values():
        assert model.predict(embeddings).shape == (2, 85, 3)
    assert list(inspect.signature(encode_context).parameters) == ["encoder", "observations", "scaler"]
    assert list(inspect.signature(train_cpu).parameters) == ["train_observations", "seed", "on_epoch"]
    assert list(inspect.signature(runner.fit_forecast_readouts).parameters) == ["train_embeddings", "train_observations"]


def test_pca_is_two_dimensional_train_only_centered_svd():
    values = np.random.Generator(np.random.PCG64(305)).normal(size=(2, 85, 12))
    pca = PCA2.fit(values)
    center, components = pca.center.copy(), pca.components.copy()
    assert pca.encode(values).shape == (2, 85, 2)
    np.testing.assert_allclose(pca.encode(values).mean(axis=(0, 1)), 0, atol=1e-14)
    np.testing.assert_array_equal(pca.center, values.reshape(-1, 12).mean(axis=0))
    np.testing.assert_allclose(pca.components.T @ pca.components, np.eye(2), atol=1e-14)
    _, _, vt = np.linalg.svd(values.reshape(-1, 12) - center, full_matrices=False)
    np.testing.assert_allclose(components @ components.T, vt[:2].T @ vt[:2], atol=1e-14)
    pca.encode(values + 10000)
    np.testing.assert_array_equal(pca.center, center)
    np.testing.assert_array_equal(pca.components, components)


def test_embedding_diagnostics_detect_small_scale_and_rank_collapse():
    diverse = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    full = embedding_diagnostics(diverse)
    assert full["eigenvalue_ratio"] == 1 and not full["flagged_near_collapse"]
    assert embedding_diagnostics(diverse * .01)["flagged_near_collapse"]
    correlated = diverse[:, :1] @ np.ones((1, 2))
    rank_one = embedding_diagnostics(correlated)
    assert min(rank_one["standard_deviations"]) >= .1
    assert rank_one["eigenvalue_ratio"] == 0 and rank_one["flagged_near_collapse"]


def toy_report(state=.2, dynamics=4., accuracy=.95, collapse=False):
    return {"state_inference_supervised_probe": {name: {"rmse_state_units": state, "r_squared": .9}
                                                 for name in ("fundamental", "liquidity")},
            "conditional_spread_response_rmse_bp": {"12": dynamics},
            "mechanism_discrimination": {"balanced_accuracy": accuracy},
            "embedding_diagnostics": {"flagged_near_collapse": collapse},
            "forecast_frozen_readouts": {"12": {"channels": {"credit_spread_bp": {"rmse": 40.}}}}}


def toy_test_report():
    reps = {f"{family}_{seed}": toy_report(.3, 4.) if family == "random" else toy_report(.25, 5.)
            for family in ("jepa", "random") for seed in TRAINING_SEEDS}
    reps["pca_2"] = toy_report(.3, 4.)
    return {"representations": reps, "references": {
        "state_inference": {"probe_four_observations_supervised": {name: {"rmse_state_units": .2}
                                                                  for name in ("fundamental", "liquidity")}},
        "conditional_spread_response_rmse_bp": {"linear_ols": {"12": 4.}},
        "forecast": {"linear_ols": {"12": {"channels": {"credit_spread_bp": {"rmse": 40.}}}}}}}


def test_usefulness_thresholds_are_inclusive_and_require_two_seeds(monkeypatch):
    runner = load_runner(monkeypatch)
    report = toy_test_report()
    report["representations"]["jepa_203"]["embedding_diagnostics"]["flagged_near_collapse"] = True
    decision = runner.decisions(report)
    assert decision["useful_seed_count"] == 2 and decision["compact_usefulness_signal"]
    report["representations"]["jepa_202"]["mechanism_discrimination"]["balanced_accuracy"] = .949
    assert not runner.decisions(report)["compact_usefulness_signal"]


def test_learning_benefit_requires_both_controls_and_state_condition(monkeypatch):
    runner = load_runner(monkeypatch)
    report = toy_test_report()
    for seed in TRAINING_SEEDS:
        report["representations"][f"jepa_{seed}"] = toy_report(.2, 3.8)
    decision = runner.decisions(report)
    assert decision["jepa_specific_benefit_threshold_met"]
    assert decision["paired_differences_negative_favors_training"]["201"]["matched_random"]["conditional_12w_rmse_bp_trained_minus_control"] < 0
    report["representations"]["pca_2"] = toy_report(.19, 4.)
    assert not runner.decisions(report)["jepa_specific_benefit_threshold_met"]
    for seed in TRAINING_SEEDS:
        report["representations"][f"jepa_{seed}"] = toy_report(.2, 3.81)
    assert not runner.decisions(report)["learning_benefit_criteria"]["median_dynamics_at_least_5_percent_below_matched_random"]


def test_seed_metric_median_range_and_restart_guard(monkeypatch, tmp_path):
    runner = load_runner(monkeypatch)
    assert runner.median_range([{"value": 1.}, {"value": 3.}, {"value": 2.}]) == {
        "value": {"median": 2., "range": [1., 3.]}}
    runner.RESULT = tmp_path / "retained.json"
    runner.ARTIFACTS = tmp_path / "weights"
    runner.RESULT.write_text('{"status":"started"}')
    with pytest.raises(SystemExit, match="Refusing additional"):
        runner.run()

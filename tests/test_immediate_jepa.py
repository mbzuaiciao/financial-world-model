"""Toy checks only; never generate test152 or execute a research training budget."""

from copy import deepcopy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from financial_world_model import immediate_jepa as treatment
from financial_world_model import jepa as original

ROOT = Path(__file__).resolve().parents[1]


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import run_immediate_jepa
    return run_immediate_jepa


def test_target_order_repetition_disjointness_scaling_and_history_isolation():
    y = np.arange(2 * 100 * 3, dtype=float).reshape(2, 100, 3)
    scaler = original.ChannelScaler.fit(y)
    context, target = treatment.training_pairs(y, scaler)
    x, future = context.reshape(2, 85, 4, 3), target.reshape(2, 85, 4, 3)
    for n in range(2):
        for i, t in enumerate(range(3, 88)):
            np.testing.assert_array_equal(x[n, i], scaler.transform(y[n, t-3:t+1]))
            np.testing.assert_array_equal(future[n, i], np.repeat(scaler.transform(y[n, t+1])[None], 4, axis=0))
            assert not set(x[n, i, :, 0]) & set(future[n, i, :, 0])
    changed = y.copy()
    changed[:, 5:] += 99999
    np.testing.assert_array_equal(treatment.training_pairs(changed, scaler)[1].reshape(2, 85, 12)[:, 0],
                                  target.reshape(2, 85, 12)[:, 0])
    assert list(inspect.signature(treatment.training_pairs).parameters) == ['train_observations', 'scaler']
    assert list(inspect.signature(treatment.train_immediate_cpu).parameters) == ['train_observations', 'seed', 'on_epoch', 'on_initial']


def test_original_loop_parity_toy_steps_and_initialization(monkeypatch):
    # Feed identical toy pairs to the unchanged reference loop. Two toy epochs,
    # six partial-inclusive batches each; not additional research runs.
    torch.set_num_threads(1)
    y = np.random.default_rng(901).normal(size=(4, 100, 3))
    monkeypatch.setattr(original, 'training_pairs', treatment.training_pairs)
    for module in (original, treatment):
        monkeypatch.setattr(module, 'EPOCHS', 2)
        monkeypatch.setattr(module, 'BATCH_SIZE', 64)
    reference = original.train_cpu(y, 201)
    initial = {}

    def capture(model):
        initial.update(deepcopy(model.state_dict()))

    actual = treatment.train_immediate_cpu(y, 201, on_initial=capture)
    assert actual.optimizer_steps == reference.optimizer_steps == 12
    for a, b in zip(actual.encoder.parameters(), reference.encoder.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(actual.random_encoder.parameters(), reference.random_encoder.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(actual.losses, reference.losses):
        for key in ('total', 'prediction', 'variance', 'covariance', 'optimizer_steps'):
            assert a[key] == b[key]
    for key in actual.random_encoder.state_dict():
        torch.testing.assert_close(initial[f'encoder.{key}'], initial[f'target_encoder.{key}'], rtol=0, atol=0)
    assert original.TRAINING_SEEDS == (201, 202, 203)


def test_original_recipe_constants_and_gradient_ema():
    assert treatment.EPOCHS == 20 and treatment.BATCH_SIZE == 256
    assert 20 * ((29750 + 255) // 256) == 2340 and 29750 % 256 == 54
    assert treatment.latent_loss is original.latent_loss
    assert treatment.TemporalJEPA is original.TemporalJEPA
    torch.manual_seed(902)
    model = treatment.TemporalJEPA()
    before = [p.clone() for p in model.target_encoder.parameters()]
    x = torch.randn(8, 12, requires_grad=True)
    y = torch.randn(8, 12, requires_grad=True)
    opt = torch.optim.AdamW(list(model.encoder.parameters()) + list(model.predictor.parameters()),
                            lr=.001, weight_decay=.0001, betas=(.9, .999), eps=1e-8, foreach=False)
    treatment.latent_loss(model, x, y)[0].backward()
    assert x.grad is not None and y.grad is None
    assert all(p.grad is None for p in model.target_encoder.parameters())
    assert all(p.grad is not None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.predictor.parameters())
    opt.step()
    model.update_target()
    for old, online, ema in zip(before, model.encoder.parameters(), model.target_encoder.parameters()):
        torch.testing.assert_close(ema, .99 * old + .01 * online.detach(), rtol=0, atol=2e-7)


def test_archived_initial_weights_and_predictor_constructor(monkeypatch):
    r = runner(monkeypatch)
    prior = json.loads((ROOT / 'docs/exp-002-results.json').read_text())
    for record in prior['training_runs']:
        torch.manual_seed(record['seed'])
        model = original.TemporalJEPA().float().cpu()
        state = torch.random.get_rng_state().clone()
        verification = r.verify_initial(model, record)
        assert verification['stored_initial_encoder_exact']
        assert verification['initial_ema_hash'] == verification['initial_encoder_hash']
        torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
        with torch.no_grad():
            model.encoder[0].weight.add_(1)
        with pytest.raises(ValueError, match='Initial encoder'):
            r.verify_initial(model, record)


def test_bootstrap_matches_independent_paired_loop_and_invalid_contrast(monkeypatch):
    r = runner(monkeypatch)
    rng = np.random.default_rng(903)
    o = rng.normal(size=(3, 75, 85)) * rng.uniform(.5, 2, (3, 75, 1))
    t = rng.normal(size=(3, 75, 85)) * rng.uniform(.3, 2, (3, 75, 1))
    actual = r.paired_bootstrap(t, o)
    draws = np.random.Generator(np.random.PCG64(153))
    expected = []
    for _ in range(2000):
        i = draws.integers(0, 75, 75)
        expected.append(np.median(1 - np.sqrt(np.mean(t[:, i]**2, axis=(1, 2))) /
                                  np.sqrt(np.mean(o[:, i]**2, axis=(1, 2)))))
    np.testing.assert_allclose(actual['percentile_95_interval'], np.quantile(expected, [.025, .975], method='linear'), atol=1e-14, rtol=0)
    assert actual['median_relative_liquidity_rmse_reduction'] == pytest.approx(
        np.median(1 - np.sqrt(np.mean(t**2, axis=(1, 2))) / np.sqrt(np.mean(o**2, axis=(1, 2)))))
    assert not r.paired_bootstrap(t, o * 0)['available']
    t[0, 0, 0] = np.nan
    assert not r.paired_bootstrap(t, o)['available']


def test_primary_gate_is_separate_and_inclusive(monkeypatch):
    r = runner(monkeypatch)

    def rep(f, l):
        return {'state_inference_supervised_probe': {n: {'rmse_state_units': v} for n, v in [('fundamental', f), ('liquidity', l)]},
                'conditional_spread_response_rmse_bp': dict.fromkeys(('1', '4', '12'), 9.),
                'mechanism_discrimination': {'balanced_accuracy': .95},
                'embedding_diagnostics': {'flagged_near_collapse': False}}

    reps = {f'{family}_{s}': rep(1.05, .8) if family == 'immediate' else rep(1., 1.)
            for s in (201, 202, 203) for family in ('immediate', 'original')}
    reps.update({name: rep(1., 1.) for name in r.RRR_TARGETS})
    test = {'representations': reps, 'references': {
        'state_inference': {'probe_four_observations_supervised': {n: {'rmse_state_units': .2} for n in ('fundamental', 'liquidity')}},
        'conditional_spread_response_rmse_bp': {'linear_ols': {'12': 1.}}}}
    decision = r.decisions(test)
    assert decision['primary_passing_seed_count'] == 3
    assert not decision['descriptive_compact_usefulness_signal']['immediate']
    reps['immediate_201']['embedding_diagnostics']['flagged_near_collapse'] = True
    assert r.decisions(test)['primary_target_effect_gate']
    reps['immediate_202']['state_inference_supervised_probe']['fundamental']['rmse_state_units'] = 1.050001
    assert not r.decisions(test)['primary_target_effect_gate']
    reps['immediate_202'] = rep(1., .800001)
    assert not r.decisions(test)['primary_target_effect_gate']
    reps['immediate_202'] = rep(1., .8)
    reps['immediate_202']['mechanism_discrimination']['balanced_accuracy'] = .94999
    assert not r.decisions(test)['primary_target_effect_gate']


def test_refuse_existing_record_or_partial_artifacts_before_generation(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    monkeypatch.setattr(r, 'RESULT', tmp_path / 'result.json')
    monkeypatch.setattr(r, 'ARTIFACTS', tmp_path / 'artifacts')
    monkeypatch.setattr(r, 'generate_histories', lambda *a, **k: pytest.fail('No generation allowed'))
    r.RESULT.touch()
    with pytest.raises(SystemExit, match='Refusing'):
        r.run()
    r.RESULT.unlink()
    r.ARTIFACTS.mkdir()
    with pytest.raises(SystemExit, match='Refusing'):
        r.run()

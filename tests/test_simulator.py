"""Structural and deterministic checks; statistical diagnostics use seed 104 only."""

from decimal import Decimal

import numpy as np
import pytest

from financial_world_model.simulator import (
    A, C, H, Q, R, SCENARIO_NAMES, deterministic_scenarios, generate_histories,
)


def test_canonical_parameters():
    np.testing.assert_array_equal(A, [[0.95, 0], [0, 0.5]])
    np.testing.assert_array_equal(Q, [[0.0975, 0], [0, 0.75]])
    np.testing.assert_array_equal(C, [100, 0, 0])
    np.testing.assert_array_equal(H, [[30, 30], [1, 0.2], [0.2, 1]])
    np.testing.assert_array_equal(R, np.diag([9, 0.0625, 0.0625]))


def test_shapes_streams_and_global_rng_unchanged():
    before = np.random.get_state()
    sample = generate_histories(3, 7, seed=17)
    repeat = generate_histories(3, 7, seed=17)
    other_seed = generate_histories(3, 7, seed=18)
    prefix = generate_histories(4, 8, seed=17)
    for field, width in (("observations", 3), ("evaluation_only_states", 2)):
        values = getattr(sample, field)
        assert values.shape == (3, 7, width)
        assert values.dtype == np.float64
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, getattr(repeat, field))
        np.testing.assert_array_equal(values, getattr(prefix, field)[:3, :7])
        assert not np.array_equal(values, getattr(other_seed, field))
        assert not np.array_equal(values[0], values[1])
    assert not np.shares_memory(sample.observations, sample.evaluation_only_states)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("n,seed", [(350, 101), (75, 102), (75, 103)])
def test_predeclared_split_integrity_only(n, seed):
    # No distributional analysis, preprocessing, or tuning on any future split.
    sample = generate_histories(n, 100, seed=seed)
    repeat = generate_histories(n, 100, seed=seed)
    assert sample.observations.shape == (n, 100, 3)
    assert sample.evaluation_only_states.shape == (n, 100, 2)
    for values, again in ((sample.observations, repeat.observations),
                          (sample.evaluation_only_states, repeat.evaluation_only_states)):
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, again)


def test_timing_and_draw_order_against_independent_scalar_reference():
    actual = generate_histories(1, 2, seed=7)
    child = np.random.SeedSequence(7).spawn(1)[0]
    rng = np.random.Generator(np.random.PCG64(child))
    f0, l0 = rng.standard_normal(2)
    noise0 = rng.standard_normal(3)
    ef, el = rng.standard_normal(2)
    f1 = 0.95 * f0 + np.sqrt(0.0975) * ef
    l1 = 0.50 * l0 + np.sqrt(0.75) * el
    noise1 = rng.standard_normal(3)
    np.testing.assert_allclose(actual.evaluation_only_states[0], [[f0, l0], [f1, l1]],
                               rtol=0, atol=1e-14)
    for t, (f, liquidity, noise) in enumerate(((f0, l0, noise0), (f1, l1, noise1))):
        expected = [100 + 30 * f + 30 * liquidity + 3 * noise[0],
                    f + 0.2 * liquidity + 0.25 * noise[1],
                    0.2 * f + liquidity + 0.25 * noise[2]]
        np.testing.assert_allclose(actual.observations[0, t], expected, rtol=0, atol=1e-12)


def test_one_observation_is_initial_state_not_first_transition():
    single = generate_histories(1, 1, seed=7)
    longer = generate_histories(1, 2, seed=7)
    np.testing.assert_array_equal(single.observations[:, 0], longer.observations[:, 0])
    np.testing.assert_array_equal(single.evaluation_only_states[:, 0],
                                  longer.evaluation_only_states[:, 0])


def test_zero_noise_scenarios_match_unrounded_canonical_examples():
    sample = deterministic_scenarios()
    q = sample.evaluation_only_states
    assert SCENARIO_NAMES == ("fundamental", "liquidity")
    assert q.shape == (2, 13, 2)
    assert sample.observations.shape == (2, 13, 3)
    np.testing.assert_array_equal(q[:, 0], np.eye(2))
    np.testing.assert_allclose(q[:, 1:], q[:, :-1] @ np.diag([0.95, 0.5]), rtol=0, atol=1e-15)
    # Decimal repeated multiplication independently extends the note's derivation.
    for i, rho in enumerate((Decimal("0.95"), Decimal("0.50"))):
        retained = Decimal(1)
        for week in range(13):
            expected = float(100 + 30 * retained)
            np.testing.assert_allclose(sample.observations[i, week, 0], expected,
                                       rtol=0, atol=1e-9)
            retained *= rho
    np.testing.assert_allclose(sample.observations[:, 0],
                               [[130, 1, 0.2], [130, 0.2, 1]], rtol=0, atol=1e-15)
    np.testing.assert_allclose(sample.observations[..., 1], q[..., 0] + 0.2 * q[..., 1])
    np.testing.assert_allclose(sample.observations[..., 2], 0.2 * q[..., 0] + q[..., 1])
    np.testing.assert_array_equal(q[0, :, 1], 0)
    np.testing.assert_array_equal(q[1, :, 0], 0)


def test_negative_spreads_are_not_clipped(monkeypatch):
    class FixedDraws:
        def standard_normal(self, size):
            return np.array([-4.0, 0.0]) if size == 2 else np.zeros(3)

    # Force a negative initial spread without searching seeds or changing parameters.
    monkeypatch.setattr(np.random, "Generator", lambda _: FixedDraws())
    sample = generate_histories(1, 1, seed=7)
    assert sample.observations[0, 0, 0] == -20


@pytest.mark.parametrize("n,t,seed,exception", [
    (0, 2, 7, ValueError), (1, 0, 7, ValueError), (1, 2, -1, ValueError),
    (1.5, 2, 7, TypeError), (1, True, 7, TypeError), (1, 2, True, TypeError),
])
def test_invalid_arguments(n, t, seed, exception):
    with pytest.raises(exception):
        generate_histories(n, t, seed=seed)

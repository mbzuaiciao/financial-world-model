"""Verify the educational export against Python; never read research splits."""

from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from financial_world_model.simulator import deterministic_scenarios, generate_histories


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "frontend/src/data/explore.json"


def test_export_metadata_and_exact_simulator_agreement():
    data = json.loads(EXPORT.read_text())
    assert data["purpose"] == "educational_only_not_train_validation_test_or_diagnostic_data"
    assert data["seed_root"] == 105
    assert data["history_observation_shape"] == [5, 100, 3]
    assert data["history_state_shape"] == [5, 100, 2]
    assert data["scenario_observation_shape"] == [2, 13, 3]
    assert data["scenario_state_shape"] == [2, 13, 2]
    assert data["scenario_order"] == ["fundamental", "liquidity"]
    assert data["scenario_weeks"] == list(range(13))
    assert data["scenario_seed"] is None
    assert data["scenario_kind"] == "zero_noise_conditional_mean_unit_displacements"
    assert data["includes_t0"] is True and data["time_unit"] == "week"
    assert data["observation_names"] == ["credit_spread", "equity_stress_proxy", "bid_ask_stress_proxy"]
    assert data["observation_units"] == ["bp", "proxy units", "proxy units"]
    assert data["state_names"] == ["fundamental_stress", "liquidity_stress"]
    assert data["state_units"] == ["state units", "state units"]
    assert data["spread_intercept_bp"] == 100
    assert data["numpy_version"] == np.__version__
    assert len(data["histories"]) == 5 and len(data["scenarios"]) == 2
    assert data["history_ids"] == [f"educational-105-{i + 1:03}" for i in range(5)]
    expected = generate_histories(5, 100, seed=105)
    for i, history in enumerate(data["histories"]):
        assert history["id"] == data["history_ids"][i]
        assert history["spawn_key"] == [i]
        np.testing.assert_array_equal(history["observations"], expected.observations[i])
        np.testing.assert_array_equal(history["educational_ground_truth_states"],
                                      expected.evaluation_only_states[i])
    scenarios = deterministic_scenarios()
    for i, scenario in enumerate(data["scenarios"]):
        assert scenario["name"] == data["scenario_order"][i]
        np.testing.assert_array_equal(scenario["observations"], scenarios.observations[i])
        np.testing.assert_array_equal(scenario["educational_ground_truth_states"],
                                      scenarios.evaluation_only_states[i])


def test_export_script_calls_only_the_educational_root(monkeypatch):
    spec = importlib.util.spec_from_file_location("export_explore", ROOT / "scripts/export_explore.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def tracked_generator(n, t, *, seed):
        calls.append((n, t, seed))
        assert seed == 105  # Reject any attempt to generate roots 101–104.
        return generate_histories(n, t, seed=seed)

    monkeypatch.setattr(module, "generate_histories", tracked_generator)
    module.export_data()
    assert calls == [(5, 100, 105)]


def test_export_regeneration_is_exact_and_does_not_write():
    before = EXPORT.read_bytes()
    result = subprocess.run([sys.executable, "scripts/export_explore.py", "--check"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert EXPORT.read_bytes() == before


@pytest.mark.parametrize("magnitude", [0, 1, 2])
def test_exported_scenario_scaling_and_illustrative_pnl(magnitude):
    data = json.loads(EXPORT.read_text())
    for scenario, rho in zip(data["scenarios"], (Decimal("0.95"), Decimal("0.50"))):
        for week in (0, 1, 4, 12):
            # Presentation formula against independent analytical Decimal values.
            spread = 100 + magnitude * (scenario["observations"][week][0] - 100)
            analytical_excess = Decimal(30) * magnitude * rho**week
            assert abs(spread - float(100 + analytical_excess)) <= 1e-9
            pnl = -50_000 * (spread - 100)
            assert abs(pnl - float(-50_000 * analytical_excess)) <= 1e-6
            assert pnl <= 0
            if week == 0:
                assert pnl == -1_500_000 * magnitude

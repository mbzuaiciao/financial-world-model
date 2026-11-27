"""Export ONLY Issue #7 educational data, using the existing Python simulator.

uv run python scripts/export_explore.py          # regenerate committed JSON
uv run python scripts/export_explore.py --check  # exact comparison, no writes
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from financial_world_model.simulator import C, SCENARIO_NAMES, deterministic_scenarios, generate_histories


DESTINATION = Path(__file__).resolve().parents[1] / "frontend/src/data/explore.json"


def export_data():
    histories = generate_histories(5, 100, seed=105)
    scenarios = deterministic_scenarios()
    ids = [f"educational-105-{i + 1:03}" for i in range(5)]
    return {
        "schema_version": 1,
        "purpose": "educational_only_not_train_validation_test_or_diagnostic_data",
        "source": "financial_world_model.simulator",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "seed_root": 105,
        "rng": "SeedSequence.spawn -> Generator(PCG64)",
        "time_unit": "week",
        "includes_t0": True,
        "observation_names": ["credit_spread", "equity_stress_proxy", "bid_ask_stress_proxy"],
        "observation_units": ["bp", "proxy units", "proxy units"],
        "state_names": ["fundamental_stress", "liquidity_stress"],
        "state_units": ["state units", "state units"],
        "history_observation_shape": [5, 100, 3],
        "history_state_shape": [5, 100, 2],
        "history_ids": ids,
        "histories": [
            {"id": history_id, "spawn_key": [i],
             "observations": histories.observations[i].tolist(),
             "educational_ground_truth_states": histories.evaluation_only_states[i].tolist()}
            for i, history_id in enumerate(ids)
        ],
        "scenario_order": list(SCENARIO_NAMES),
        "scenario_observation_shape": [2, 13, 3],
        "scenario_state_shape": [2, 13, 2],
        "scenario_weeks": list(range(13)),
        "scenario_kind": "zero_noise_conditional_mean_unit_displacements",
        "scenario_seed": None,
        "spread_intercept_bp": float(C[0]),
        "scenarios": [
            {"name": name, "observations": scenarios.observations[i].tolist(),
             "educational_ground_truth_states": scenarios.evaluation_only_states[i].tolist()}
            for i, name in enumerate(SCENARIO_NAMES)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on export drift; do not write.")
    args = parser.parse_args()
    rendered = json.dumps(export_data(), indent=2, allow_nan=False) + "\n"
    if args.check:
        if not DESTINATION.exists() or DESTINATION.read_text() != rendered:
            raise SystemExit("Educational export differs; regenerate in the pinned environment and review.")
        print("Educational export matches exactly (root 105, five histories, two scenarios).")
    else:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        DESTINATION.write_text(rendered)
        print(f"Wrote {DESTINATION}")

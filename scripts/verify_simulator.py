"""Run Issue #5's fixed diagnostic, never the future test split.

Usage: uv run python scripts/verify_simulator.py [--output path.json]
Always reports every check; exits 1 on any failure. No tuning options.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from financial_world_model.simulator import deterministic_scenarios, generate_histories


def verify():
    sample = generate_histories(2_000, 100, seed=104)
    q = sample.evaluation_only_states
    y = sample.observations
    checks = {}

    def check(name, value, target, tolerance, units):
        checks[name] = {
            "value": float(value), "target": target, "absolute_tolerance": tolerance,
            "units": units, "passed": bool(abs(value - target) <= tolerance),
        }

    # Literal independent references from the canonical note, not simulator constants.
    a = np.diag([0.95, 0.50])
    h = np.array([[30, 30], [1, 0.2], [0.2, 1]])
    c = np.array([100, 0, 0])
    for k, (name, rho) in enumerate((("fundamental", 0.95), ("liquidity", 0.50))):
        check(f"{name}_mean", q[..., k].mean(), 0, 0.06, "state units")
        check(f"{name}_variance", q[..., k].var(ddof=0), 1, 0.10, "state units squared")
        # Slice each history BEFORE flattening; never create cross-history lag pairs.
        lag = np.corrcoef(q[:, :-1, k].ravel(), q[:, 1:, k].ravel())[0, 1]
        check(f"{name}_lag_one_correlation", lag, rho, 0.03, "dimensionless")
    cross = np.corrcoef(q[..., 0].ravel(), q[..., 1].ravel())[0, 1]
    check("cross_state_correlation", cross, 0, 0.06, "dimensionless")

    observation_residuals = y - c - q @ h.T
    transition_residuals = q[:, 1:] - q[:, :-1] @ a.T
    for prefix, residuals, sds, names, units in (
        ("observation", observation_residuals, [3, 0.25, 0.25],
         ["spread", "equity_proxy", "bid_ask_proxy"], ["bp", "proxy units", "proxy units"]),
        ("transition", transition_residuals, np.sqrt([0.0975, 0.75]),
         ["fundamental", "liquidity"], ["state units", "state units"]),
    ):
        for k, (sd, name, unit) in enumerate(zip(sds, names, units)):
            values = residuals[..., k]
            check(f"{prefix}_{name}_residual_mean", values.mean(), 0, float(0.05 * sd), unit)
            check(f"{prefix}_{name}_residual_sd", values.std(ddof=0), float(sd),
                  float(0.05 * sd), unit)

    scenarios = deterministic_scenarios()
    weeks = np.array([0, 1, 4, 12])
    expected = 100 + 30 * np.array([0.95, 0.50])[:, None] ** weeks
    error = np.max(np.abs(scenarios.observations[:, weeks, 0] - expected))
    check("scenario_max_spread_error", error, 0, 1e-9, "bp")

    return {
        "issue": 5,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.system(), "machine": platform.machine()},
        "diagnostic": {"seed_root": 104, "histories": 2_000, "observations_per_history": 100,
                       "weeks": "0..99", "rng": "SeedSequence.spawn -> Generator(PCG64)",
                       "variance_sd_ddof": 0, "lag_correlation": "pooled within-history pairs"},
        "checks": checks,
        "negative_spread_fraction": float(np.mean(y[..., 0] < 0)),
        "all_passed": all(item["passed"] for item in checks.values()),
        "limitations": "Fixed-model implementation sanity checks, not formal inference or real-market validation. Negative spreads are allowed; no positivity gate.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write the complete result as JSON.")
    args = parser.parse_args()
    result = verify()
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(report, end="")
    if args.output is not None:
        args.output.write_text(report)
    raise SystemExit(0 if result["all_passed"] else 1)

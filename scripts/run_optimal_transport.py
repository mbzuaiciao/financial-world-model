"""EXP-015: fixed NumPy-only CPU exercise; refuses to overwrite its result."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np


SEED = 20261211
N = 100_000  # Per normal sample: shared source/map sample, then independent target.
RTOL = ATOL = 1e-12
DISTANCE_REL_TOL = 0.01
MIDPOINT_ABS_TOL_BP = 0.5
RESULT = Path(__file__).resolve().parents[1] / "docs/exp-015-results.json"
COMMAND = "UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_optimal_transport.py"


def transport(x):
    """Match source and target percentiles: (x - 100)/10 = (T(x) - 150)/20."""
    return 150.0 + 2.0 * (x - 100.0)


def displacement_parameters(t):
    """A shared standard normal has affine mean and standard deviation along t."""
    return 100.0 + 50.0 * t, 10.0 + 10.0 * t


def summarize(x):
    return {
        "count": int(x.size),
        "mean_bp": float(np.mean(x)),
        "std_bp": float(np.std(x, ddof=0)),
        "variance_bp2": float(np.var(x, ddof=0)),
    }


def exercise(record):
    checks = record["checks"]

    def identity(name, actual, expected):
        checks[name] = {
            "passed": bool(np.allclose(actual, expected, rtol=RTOL, atol=ATOL)),
            "max_absolute_error": float(np.max(np.abs(np.asarray(actual) - expected))),
            "rtol": RTOL,
            "atol": ATOL,
        }

    def bounded(name, error, tolerance):
        checks[name] = {"passed": bool(np.isfinite(error) and error <= tolerance),
                        "absolute_error": float(error), "tolerance": tolerance}

    w2_squared = (150.0 - 100.0) ** 2 + (20.0 - 10.0) ** 2
    w2 = float(np.sqrt(w2_squared))
    mixture_mean = (100.0 + 150.0) / 2.0
    mixture_variance = (10.0**2 + (100.0 - mixture_mean)**2
                        + 20.0**2 + (150.0 - mixture_mean)**2) / 2.0
    record["analytic"] = {
        "endpoint_w2_squared_bp2": w2_squared,
        "endpoint_w2_bp": w2,
        "displacement": {str(t): {"mean_bp": displacement_parameters(t)[0],
                                   "std_bp": displacement_parameters(t)[1],
                                   "variance_bp2": displacement_parameters(t)[1]**2}
                         for t in (0.0, 0.5, 1.0)},
        "mixture_mean_bp": mixture_mean,
        "mixture_variance_bp2": mixture_variance,
    }
    identity("analytic_endpoint_w2_squared", w2_squared, 2600.0)
    identity("analytic_endpoint_w2", w2, np.sqrt(2600.0))
    identity("analytic_displacement_parameters",
             [displacement_parameters(t) for t in (0.0, 0.5, 1.0)],
             np.array([[100.0, 10.0], [125.0, 15.0], [150.0, 20.0]]))
    identity("analytic_mixture_moments", [mixture_mean, mixture_variance],
             np.array([125.0, 875.0]))
    identity("analytic_midpoint_variance", displacement_parameters(0.5)[1]**2, 225.0)

    # Deterministic three-point quadrature: E[Z]=0, E[Z²]=1. It integrates
    # these quadratic transport costs exactly, without a Monte Carlo rerun.
    z_exact = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
    weights = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    source_exact = 100.0 + 10.0 * z_exact
    target_exact = transport(source_exact)
    midpoint_exact = (source_exact + target_exact) / 2.0
    identity("quadrature_endpoint_cost", weights @ (target_exact-source_exact)**2, 2600.0)
    identity("quadrature_midpoint_cost", weights @ (midpoint_exact-source_exact)**2, 650.0)
    identity("quadrature_midpoint_variance", weights @ (midpoint_exact-125.0)**2, 225.0)

    rng = np.random.Generator(np.random.PCG64(SEED))
    z = rng.standard_normal(N)
    x0 = 100.0 + 10.0 * z
    x1 = transport(x0)
    midpoint = (x0 + x1) / 2.0
    # The second normal draw call is independent of z. Do not reuse z here.
    independent_target = 150.0 + 20.0 * rng.standard_normal(N)
    # Exact 50/50 component counts, independent observations, no extra RNG draws.
    # This is a stratified mixture sample, not an average of paired spreads.
    mixture = np.concatenate((x0[:N // 2], independent_target[:N // 2]))
    identity("sample_map_pushforward", x1, 150.0 + 20.0 * z)
    identity("sample_displacement_midpoint", midpoint, 125.0 + 15.0 * z)
    record["empirical_distributions"] = {
        name: summarize(values) for name, values in
        (("source", x0), ("transported_target", x1),
         ("independent_target", independent_target), ("midpoint", midpoint),
         ("stratified_mixture", mixture))
    }
    coupled = float(np.sqrt(np.mean((x1 - x0)**2)))
    independent = float(np.sqrt(np.mean((np.sort(independent_target) - np.sort(x0))**2)))
    record["empirical_distances"] = {}
    for name, value in (("coupled", coupled), ("independent_sorted", independent)):
        deviation = abs(value / w2 - 1.0)
        record["empirical_distances"][name] = {
            "w2_bp": value, "relative_deviation": deviation,
            "relative_deviation_percent": 100.0 * deviation,
        }
        bounded(name + "_w2_relative_deviation", deviation, DISTANCE_REL_TOL)
    stats = record["empirical_distributions"]["midpoint"]
    bounded("midpoint_mean_bp", abs(stats["mean_bp"] - 125.0), MIDPOINT_ABS_TOL_BP)
    bounded("midpoint_std_bp", abs(stats["std_bp"] - 15.0), MIDPOINT_ABS_TOL_BP)


def main():
    # Reserve the result before sampling. A failure is retained, never overwritten.
    with RESULT.open("x", encoding="utf-8") as handle:
        record = {
            "experiment": "EXP-015", "issue": 44,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": COMMAND, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": SEED, "normal_draws_per_sample": N, "total_standard_normal_draws": 2 * N,
            "rng": "numpy.random.Generator(PCG64); source first, independent target second",
            "mixture_sampling": "first 50000 source + first 50000 independent target; exact 50/50 counts",
            "moment_convention": "population moments (ddof=0)",
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "platform": platform.platform(), "device": "CPU",
            "status": "started", "checks": {},
        }
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.flush()
        try:
            exercise(record)
            record["status"] = "passed" if all(c["passed"] for c in record["checks"].values()) else "failed_checks"
        except Exception:
            record["status"] = "execution_failed"
            record["exception"] = traceback.format_exc()
        record["failed_checks"] = [name for name, check in record["checks"].items() if not check["passed"]]
        handle.seek(0)
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.truncate()
    print(json.dumps(record, indent=2, allow_nan=False))
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

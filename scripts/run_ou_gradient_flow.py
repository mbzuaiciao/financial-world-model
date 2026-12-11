"""EXP-016: fixed OU particle/marginal/gradient-flow exercise; execute once."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np


KAPPA, THETA, ETA = 0.5, 150.0, 20.0
M0, S0 = 100.0, 10.0
D = ETA**2 / 2.0
V_INF = D / KAPPA
S_INF = np.sqrt(V_INF)
SEED, N = 20261212, 100_000
PARTICLE_DT, EULER_DT, END = 0.5, 0.01, 8.0
REPORT_TIMES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
RTOL = ATOL = 1e-12
RESULT = Path(__file__).resolve().parents[1] / "docs/exp-016-results.json"
COMMAND = "UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_ou_gradient_flow.py"


def analytic(t):
    m = THETA + (M0 - THETA) * np.exp(-KAPPA * t)
    v = V_INF + (S0**2 - V_INF) * np.exp(-2.0 * KAPPA * t)
    return m, np.sqrt(v)


def negative_gradient(m, s):
    return KAPPA * (THETA - m), D / s - KAPPA * s


def conditional_variance(h):
    return ETA**2 * (-np.expm1(-2.0 * KAPPA * h)) / (2.0 * KAPPA)


def gaussian_kl(m, s):
    """Dimensionless KL(N(m,s²) || N(theta,s_inf²)); s must be positive."""
    return np.log(S_INF / s) + (s**2 + (m - THETA)**2) / (2.0 * V_INF) - 0.5


def gaussian_record(m, s):
    return {"mean_bp": float(m), "sd_bp": float(s),
            "w2_to_stationary_bp": float(np.hypot(m - THETA, s - S_INF)),
            "kl_to_stationary": float(gaussian_kl(m, s))}


def exercise(record):
    checks = record["checks"]

    def identity(name, actual, expected):
        checks[name] = {"passed": bool(np.allclose(actual, expected, rtol=RTOL, atol=ATOL)),
                        "max_absolute_error": float(np.max(np.abs(np.asarray(actual) - expected))),
                        "rtol": RTOL, "atol": ATOL}

    def bounded(name, error, tolerance):
        checks[name] = {"passed": bool(np.isfinite(error) and error <= tolerance),
                        "absolute_error": float(error), "tolerance": tolerance}

    times = np.arange(round(END / EULER_DT) + 1) * EULER_DT
    exact_m, exact_s = analytic(times)
    identity("stationary_parameters", [THETA, V_INF, S_INF], [150.0, 400.0, 20.0])
    identity("initial_conditions", analytic(0.0), [100.0, 10.0])
    identity("stationary_moment_derivatives", [*negative_gradient(THETA, S_INF),
                                              ETA**2 - 2.0 * KAPPA * V_INF], [0.0]*3)
    identity("stationary_kl", gaussian_kl(THETA, S_INF), 0.0)
    # Differentiate the exact formulas analytically, not with finite differences.
    dm = -KAPPA * (M0 - THETA) * np.exp(-KAPPA * times)
    dv = -2.0 * KAPPA * (S0**2 - V_INF) * np.exp(-2.0 * KAPPA * times)
    identity("mean_moment_equation", dm, KAPPA * (THETA - exact_m))
    identity("variance_moment_equation", dv, ETA**2 - 2.0 * KAPPA * exact_s**2)
    identity("sd_negative_gradient_equation", dv / (2.0 * exact_s),
             negative_gradient(exact_m, exact_s)[1])
    h = np.array([0.0, 0.5, 1.0, 2.0, 8.0])
    identity("transition_conditional_variance", conditional_variance(h),
             400.0 * (1.0 - np.exp(-h)))
    a = np.exp(-KAPPA * PARTICLE_DT)
    q = conditional_variance(PARTICLE_DT)
    identity("transition_propagates_marginal_mean", THETA + (exact_m[:-50]-THETA)*a,
             exact_m[50:])
    identity("transition_propagates_marginal_variance", a**2 * exact_s[:-50]**2 + q,
             exact_s[50:]**2)
    # F = D KL is the unshifted Gaussian free energy minus D/2 when s_ref=s_inf.
    raw_energy = KAPPA / 2.0 * ((exact_m-THETA)**2 + exact_s**2) - D*np.log(exact_s/S_INF)
    identity("free_energy_kl_identity", raw_energy - D/2.0, D*gaussian_kl(exact_m, exact_s))

    # Both Euler components use the previous state. No adaptive steps or tuning.
    euler_m, euler_s = np.empty_like(times), np.empty_like(times)
    euler_m[0], euler_s[0] = M0, S0
    for i in range(times.size - 1):
        gm, gs = negative_gradient(euler_m[i], euler_s[i])
        euler_m[i+1] = euler_m[i] + EULER_DT * gm
        euler_s[i+1] = euler_s[i] + EULER_DT * gs

    # Keep particle index fixed through time: independent histories, not new
    # marginal resamples. Initial normals first, then 16 innovation vectors.
    rng = np.random.Generator(np.random.PCG64(SEED))
    particles = M0 + S0 * rng.standard_normal(N)
    particle_times = np.arange(round(END / PARTICLE_DT) + 1) * PARTICLE_DT
    particle_m, particle_s = [], []
    for i in range(particle_times.size):
        if i:
            particles = THETA + (particles - THETA) * a + np.sqrt(q) * rng.standard_normal(N)
        particle_m.append(float(np.mean(particles)))
        particle_s.append(float(np.std(particles, ddof=0)))
    particle_m, particle_s = np.array(particle_m), np.array(particle_s)
    record["particles_full_grid"] = {"times_weeks": particle_times.tolist(),
                                      "mean_bp": particle_m.tolist(), "sd_bp": particle_s.tolist()}
    record["transition"] = {"decay": float(a), "conditional_variance_bp2": float(q)}
    record["reports"] = []
    for t in REPORT_TIMES:
        i, j = round(t / EULER_DT), round(t / PARTICLE_DT)
        errors = {"particle_mean_bp": abs(particle_m[j]-exact_m[i]),
                  "particle_sd_bp": abs(particle_s[j]-exact_s[i]),
                  "euler_mean_bp": abs(euler_m[i]-exact_m[i]),
                  "euler_sd_bp": abs(euler_s[i]-exact_s[i]),
                  "euler_w2_to_exact_bp": np.hypot(euler_m[i]-exact_m[i], euler_s[i]-exact_s[i])}
        record["reports"].append({"time_weeks": t,
                                  "exact": gaussian_record(exact_m[i], exact_s[i]),
                                  "particles": {"mean_bp": float(particle_m[j]), "sd_bp": float(particle_s[j])},
                                  "euler": gaussian_record(euler_m[i], euler_s[i]),
                                  "absolute_errors": {k: float(v) for k, v in errors.items()}})
        for name, error in errors.items():
            tol = 0.5 if name.startswith("particle") else (0.3 if "w2" in name else 0.2)
            bounded(f"t={t}:{name}", error, tol)
    record["max_reported_discrepancies"] = {
        name: max(row["absolute_errors"][name] for row in record["reports"])
        for name in record["reports"][0]["absolute_errors"]}
    record["max_euler_full_grid_discrepancies"] = {
        "mean_bp": float(np.max(np.abs(euler_m-exact_m))),
        "sd_bp": float(np.max(np.abs(euler_s-exact_s))),
        "w2_to_exact_bp": float(np.max(np.hypot(euler_m-exact_m, euler_s-exact_s)))}

    record["gaussian_full_grids"] = {}
    for name, m, s in (("exact", exact_m, exact_s), ("euler", euler_m, euler_s)):
        kl = gaussian_kl(m, s)
        w2 = np.hypot(m-THETA, s-S_INF)
        delta = np.diff(kl)
        record["gaussian_full_grids"][name] = {
            "start_weeks": 0.0, "end_weeks": END, "dt_weeks": EULER_DT, "count": int(times.size),
            "kl_values": kl.tolist(), "kl_initial": float(kl[0]), "kl_final": float(kl[-1]),
            "max_kl_increment": float(np.max(delta)), "min_sd_bp": float(np.min(s)),
            "initial": gaussian_record(m[0], s[0]), "final": gaussian_record(m[-1], s[-1])}
        bounded(name + ":kl_nonincreasing", max(0.0, float(np.max(delta))), ATOL)
        checks[name + ":finite"] = {"passed": bool(np.all(np.isfinite([m, s, kl, w2])))}
        checks[name + ":positive_sd"] = {"passed": bool(np.all(s > 0.0)), "min_sd_bp": float(np.min(s))}
    checks["particles:finite"] = {"passed": bool(np.all(np.isfinite([particle_m, particle_s])))}
    checks["particles:positive_sd"] = {"passed": bool(np.all(particle_s > 0.0)),
                                       "min_sd_bp": float(np.min(particle_s))}


def main():
    with RESULT.open("x", encoding="utf-8") as handle:
        record = {
            "experiment": "EXP-016", "issue": 46, "status": "started",
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "command": COMMAND,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "platform": platform.platform(), "device": "CPU",
            "configuration": {"kappa_per_week": KAPPA, "theta_bp": THETA,
                              "eta_bp_per_sqrt_week": ETA, "initial_mean_bp": M0, "initial_sd_bp": S0,
                              "stationary_variance_bp2": V_INF, "seed": SEED, "histories": N,
                              "particle_dt_weeks": PARTICLE_DT, "euler_dt_weeks": EULER_DT,
                              "end_weeks": END, "report_times_weeks": REPORT_TIMES,
                              "rng": "numpy.random.Generator(PCG64)",
                              "draw_order": "100000 initial normals; then 100000 independent innovations at each of 16 steps, chronological order",
                              "total_normal_draws": 17*N, "particle_sd_ddof": 0},
            "tolerances": {"algebraic_rtol": RTOL, "algebraic_atol": ATOL, "particle_moment_bp": 0.5,
                           "euler_moment_bp": 0.2, "euler_w2_bp": 0.3, "kl_increment_atol": ATOL},
            "checks": {}}
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.flush()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                exercise(record)
            record["status"] = "passed" if all(c["passed"] for c in record["checks"].values()) else "failed_checks"
        except Exception:
            record["status"] = "execution_failed"
            record["exception"] = traceback.format_exc()
        record["failed_checks"] = [k for k, v in record["checks"].items() if not v["passed"]]
        handle.seek(0)
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.truncate()
    print(json.dumps({k: record[k] for k in ("status", "failed_checks", "reports", "max_reported_discrepancies") if k in record}, indent=2))
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

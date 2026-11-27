"""Run the fixed EXP-001 protocol once; refuses to overwrite the test record.

Commit the implementation/protocol first, then:
    uv run python scripts/run_baselines.py
The validation record is written before generating test root 103. Inspect the
existing JSON for subsequent work instead of rerunning this benchmark silently.
"""

import json
import platform
from pathlib import Path
import subprocess

import numpy as np

from financial_world_model.baselines import (
    HORIZONS, ORIGINS, causal_windows, fit_affine_ols,
    fit_linear_forecasters, predict_forecasters,
)
from financial_world_model.simulator import A, C, H, generate_histories


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs/exp-001-results.json"
CHANNELS = ("credit_spread_bp", "equity_stress_proxy_units", "bid_ask_stress_proxy_units")
STATES = ("fundamental", "liquidity")


def state_metrics(estimate, truth):
    error = estimate - truth
    sse = np.sum(error**2, axis=(0, 1))
    sst = np.sum((truth - truth.mean(axis=(0, 1)))**2, axis=(0, 1))
    return {name: {"rmse_state_units": float(np.sqrt(np.mean(error[..., i]**2))),
                   "r_squared": float(1 - sse[i] / sst[i])}
            for i, name in enumerate(STATES)}


def discrimination(estimate, truth):
    difference = truth[..., 0] - truth[..., 1]
    fundamental, liquidity = difference >= 0.5, difference <= -0.5
    predicted_fundamental = estimate[..., 0] >= estimate[..., 1]  # Fixed tie convention.
    recalls = [np.mean(predicted_fundamental[fundamental]),
               np.mean(~predicted_fundamental[liquidity])]
    return {"balanced_accuracy": float(np.mean(recalls)),
            "fundamental_recall": float(recalls[0]), "liquidity_recall": float(recalls[1]),
            "fundamental_count": int(fundamental.sum()), "liquidity_count": int(liquidity.sum()),
            "subset_size": int(fundamental.sum() + liquidity.sum())}


def error_metrics(errors):
    return {"mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors**2)))}


def fit_evaluation_probes(train_observations, train_evaluation_only_states):
    """Supervised diagnostics ONLY; these objects never feed forecast models."""
    windows = causal_windows(train_observations)
    labels = train_evaluation_only_states[:, ORIGINS].reshape(-1, 2)
    return {
        "probe_last_observation_supervised": fit_affine_ols(windows[:, :, -1].reshape(-1, 3), labels),
        "probe_four_observations_supervised": fit_affine_ols(windows.reshape(-1, 12), labels),
    }


def evaluate_split(histories, linear_models, probes):
    # Generate predictions FIRST using observations only. Truth enters scoring afterward.
    y = histories.observations
    predictions, filtered_mean, covariance = predict_forecasters(y, linear_models)
    windows = causal_windows(y)
    estimates = {
        "probe_last_observation_supervised": probes["probe_last_observation_supervised"].predict(windows[:, :, -1]),
        "probe_four_observations_supervised": probes["probe_four_observations_supervised"].predict(windows.reshape(*windows.shape[:2], 12)),
        "kalman_known": filtered_mean,
    }
    truth = histories.evaluation_only_states[:, ORIGINS]
    regimes = {"fundamental_dominant": truth[..., 0] - truth[..., 1] >= 0.5,
               "liquidity_dominant": truth[..., 1] - truth[..., 0] >= 0.5}
    report = {
        "histories": len(y), "origins_per_history": 85, "total_origins": len(y) * 85,
        "state_inference": {name: state_metrics(estimate, truth) for name, estimate in estimates.items()},
        "mechanism_discrimination": {name: discrimination(estimate, truth) for name, estimate in estimates.items()},
        "forecast": {}, "conditional_spread_response_rmse_bp": {},
        "kalman_shared_posterior_covariance": covariance.tolist(),
    }
    for name, forecasts in predictions.items():
        report["forecast"][name] = {}
        report["conditional_spread_response_rmse_bp"][name] = {}
        for h in HORIZONS:
            errors = forecasts[h] - y[:, ORIGINS + h]
            report["forecast"][name][str(h)] = {
                "channels": {channel: error_metrics(errors[..., i]) for i, channel in enumerate(CHANNELS)},
                "spread_by_regime": {regime: {"count": int(mask.sum()), **error_metrics(errors[..., 0][mask])}
                                     for regime, mask in regimes.items()},
            }
            # Evaluation-only conditional target, never an OLS forecast training target.
            conditional = C[0] + truth @ (H[0] @ np.linalg.matrix_power(A, h))
            difference = (forecasts[h][..., 0] - C[0]) - (conditional - C[0])
            report["conditional_spread_response_rmse_bp"][name][str(h)] = float(np.sqrt(np.mean(difference**2)))
    return report, predictions


def paired_history_bootstrap(persistence_errors, linear_errors):
    """Paired whole-history resampling, recomputing pooled RMSE in every draw."""
    if persistence_errors.shape != linear_errors.shape or persistence_errors.shape != (75, 85):
        raise ValueError("EXP-001 bootstrap requires paired (75,85) errors")
    persistence_sse = np.sum(persistence_errors**2, axis=1)
    linear_sse = np.sum(linear_errors**2, axis=1)
    rng = np.random.Generator(np.random.PCG64(106))
    indices = rng.integers(0, 75, size=(2000, 75))
    persistence_rmse = np.sqrt(persistence_sse[indices].sum(axis=1) / (75 * 85))
    linear_rmse = np.sqrt(linear_sse[indices].sum(axis=1) / (75 * 85))
    relative = (persistence_rmse - linear_rmse) / persistence_rmse
    point = 1 - np.sqrt(linear_sse.sum() / persistence_sse.sum())
    interval = np.quantile(relative, [0.025, 0.975], method="linear")
    return {"relative_improvement": float(point), "percentile_95_interval": interval.tolist(),
            "seed_root": 106, "replicates": 2000, "unit": "fraction",
            "resampling_unit": "paired whole test history, 85 origins retained",
            "quantile_method": "linear", "interval_crosses_zero": bool(interval[0] <= 0 <= interval[1]),
            "improvement_at_least_5_percent": bool(point >= 0.05)}


def summary(report):
    return {"spread_rmse_12w_bp": {name: metrics["12"]["channels"][CHANNELS[0]]["rmse"]
                                   for name, metrics in report["forecast"].items()},
            "state_inference": report["state_inference"],
            "mechanism_discrimination": report["mechanism_discrimination"]}


def run():
    if RESULT.exists():
        raise SystemExit(f"Refusing to overwrite {RESULT}; root 103 has already been inspected.")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit the implementation/protocol before running the fixed test experiment.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    result = {
        "experiment": "EXP-001", "frozen_implementation_commit": commit,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.system(), "machine": platform.machine()},
        "protocol": {"roots": {"train": 101, "validation": 102, "test": 103},
                     "histories": {"train": 350, "validation": 75, "test": 75},
                     "observations_per_history": 100, "window_length": 4,
                     "origin_first": 3, "origin_last_inclusive": 87, "origins_per_history": 85,
                     "horizons": list(HORIZONS), "scaling": "train-only feature mean/std ddof=0, zero SD -> 1",
                     "ols": "affine multi-output lstsq rcond=None; separate horizon fits; no search",
                     "kalman": "known parameters; reset N(0,I) per window; no smoothing",
                     "probe_labels": "train only, evaluation diagnostics only",
                     "primary_threshold": 0.05, "state_rmse_threshold_strict": 0.5,
                     "balanced_accuracy_threshold": 0.80, "dominance_margin": 0.5},
        "test_root_status": "not yet evaluated by EXP-001",
    }

    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    try:
        train = generate_histories(350, 100, seed=101)
        linear_models = fit_linear_forecasters(train.observations)
        probes = fit_evaluation_probes(train.observations, train.evaluation_only_states)
        validation = generate_histories(75, 100, seed=102)
        result["validation"], _ = evaluate_split(validation, linear_models, probes)
        result["protocol_frozen_before_test"] = True
        save()  # Preserve validation before generating/inspecting test data.
        print("Validation complete; choices frozen before test:")
        print(json.dumps(summary(result["validation"]), indent=2), flush=True)
        result["test_root_status"] = "inspected: reused benchmark only; reserve a fresh confirmatory root in later work"
        save()  # Mark inspected even if a subsequent test-stage exception occurs.
        test = generate_histories(75, 100, seed=103)
        result["test"], predictions = evaluate_split(test, linear_models, probes)
        target = test.observations[:, ORIGINS + 12, 0]
        result["primary_contrast"] = paired_history_bootstrap(
            predictions["persistence"][12][..., 0] - target,
            predictions["linear_ols"][12][..., 0] - target)
        kalman_states = result["test"]["state_inference"]["kalman_known"]
        kalman_accuracy = result["test"]["mechanism_discrimination"]["kalman_known"]["balanced_accuracy"]
        result["state_inference_signal"] = {
            "each_rmse_below_0_5": all(values["rmse_state_units"] < 0.5 for values in kalman_states.values()),
            "balanced_accuracy_at_least_0_80": kalman_accuracy >= 0.80,
        }
        result["status"] = "complete; usefulness thresholds are outcomes, not acceptance gates"
        save()
        print("Test complete (do not rerun root 103 silently):")
        print(json.dumps({**summary(result["test"]), "primary_contrast": result["primary_contrast"],
                          "state_inference_signal": result["state_inference_signal"]}, indent=2))
        print(f"Full channel/regime/inference/dynamics results: {RESULT}")
    except Exception as error:
        result["status"] = "implementation/run failure; retained without retuning"
        result["failure"] = repr(error)
        save()
        raise


if __name__ == "__main__":
    run()

"""EXP-002: exactly three fixed CPU runs, then one fresh-test evaluation.

Commit implementation/protocol first. Run: uv run python scripts/run_jepa.py
No seed/architecture/epoch overrides or resume; retain the result even on failure.
"""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from financial_world_model.baselines import HORIZONS, ORIGINS, fit_affine_ols, fit_linear_forecasters
from financial_world_model.jepa import (
    TRAINING_SEEDS, ChannelScaler, PCA2, context_features, embedding_diagnostics, encode_context, train_cpu,
)
from financial_world_model.simulator import A, C, H, generate_histories
# Import helpers, never the EXP-001 runner: no root 103 generation/scoring here.
from run_baselines import (
    CHANNELS, discrimination, error_metrics, evaluate_split, fit_evaluation_probes, state_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs/exp-002-results.json"
ARTIFACTS = ROOT / "artifacts/exp-002"


def fit_forecast_readouts(train_embeddings, train_observations):
    """Frozen representation -> observations; no economic labels accepted."""
    features = train_embeddings.reshape(-1, 2)
    return {h: fit_affine_ols(features, train_observations[:, ORIGINS + h].reshape(-1, 3))
            for h in HORIZONS}


def representation_report(embeddings, histories, forecast_readouts, supervised_state_probe):
    forecasts = {h: model.predict(embeddings) for h, model in forecast_readouts.items()}
    inferred_state = supervised_state_probe.predict(embeddings)
    # Hidden states enter scoring only after all predictions are made.
    truth = histories.evaluation_only_states[:, ORIGINS]
    regimes = {"fundamental_dominant": truth[..., 0] - truth[..., 1] >= .5,
               "liquidity_dominant": truth[..., 1] - truth[..., 0] >= .5}
    report = {"state_inference_supervised_probe": state_metrics(inferred_state, truth),
              "mechanism_discrimination": discrimination(inferred_state, truth),
              "embedding_diagnostics": embedding_diagnostics(embeddings),
              "forecast_frozen_readouts": {}, "conditional_spread_response_rmse_bp": {}}
    for h, forecast in forecasts.items():
        error = forecast - histories.observations[:, ORIGINS + h]
        report["forecast_frozen_readouts"][str(h)] = {
            "channels": {name: error_metrics(error[..., k]) for k, name in enumerate(CHANNELS)},
            "spread_by_regime": {name: {"count": int(mask.sum()), **error_metrics(error[..., 0][mask])}
                                 for name, mask in regimes.items()}}
        conditional = C[0] + truth @ (H[0] @ np.linalg.matrix_power(A, h))
        report["conditional_spread_response_rmse_bp"][str(h)] = float(np.sqrt(np.mean(
            ((forecast[..., 0] - C[0]) - (conditional - C[0]))**2)))
    return report


def median_range(reports):
    """Aggregate all same-shaped numeric score fields, not an ensemble model."""
    first = reports[0]
    if isinstance(first, dict):
        return {key: median_range([report[key] for report in reports]) for key in first}
    if isinstance(first, list):
        return [median_range([report[i] for report in reports]) for i in range(len(first))]
    if isinstance(first, bool):
        return {"true_count": sum(reports), "total": len(reports)}
    return {"median": float(np.median(reports)), "range": [float(min(reports)), float(max(reports))]}


def state_rmse(report, name):
    return report["state_inference_supervised_probe"][name]["rmse_state_units"]


def dynamics_rmse(report):
    return report["conditional_spread_response_rmse_bp"]["12"]


def mean_state_rmse(report):
    return (state_rmse(report, "fundamental") + state_rmse(report, "liquidity")) / 2


def decisions(test):
    representations, references = test["representations"], test["references"]
    raw_states = references["state_inference"]["probe_four_observations_supervised"]
    raw_response = references["conditional_spread_response_rmse_bp"]["linear_ols"]["12"]
    raw_forecast = references["forecast"]["linear_ols"]["12"]["channels"][CHANNELS[0]]["rmse"]
    per_seed, paired = {}, {}
    trained = [representations[f"jepa_{seed}"] for seed in TRAINING_SEEDS]
    random = [representations[f"random_{seed}"] for seed in TRAINING_SEEDS]
    pca = representations["pca_2"]
    for seed, report, control in zip(TRAINING_SEEDS, trained, random):
        ratios = {name: state_rmse(report, name) / raw_states[name]["rmse_state_units"]
                  for name in ("fundamental", "liquidity")}
        criteria = {"both_state_rmse_within_1_25_raw_probe": all(value <= 1.25 for value in ratios.values()),
                    "balanced_accuracy_at_least_0_95": report["mechanism_discrimination"]["balanced_accuracy"] >= .95,
                    "conditional_response_within_1_25_raw_ols": dynamics_rmse(report) <= 1.25 * raw_response,
                    "no_test_collapse": not report["embedding_diagnostics"]["flagged_near_collapse"]}
        forecast = report["forecast_frozen_readouts"]["12"]["channels"][CHANNELS[0]]["rmse"]
        per_seed[str(seed)] = {"criteria": criteria, "useful": all(criteria.values()),
                               "state_rmse_ratios_to_raw_probe": ratios,
                               "conditional_response_ratio_to_raw_ols": dynamics_rmse(report) / raw_response,
                               "realized_12w_spread_rmse_ratio_to_raw_ols_complementary": forecast / raw_forecast}
        paired[str(seed)] = {name: {
            "fundamental_state_rmse_trained_minus_control": state_rmse(report, "fundamental") - state_rmse(other, "fundamental"),
            "liquidity_state_rmse_trained_minus_control": state_rmse(report, "liquidity") - state_rmse(other, "liquidity"),
            "conditional_12w_rmse_bp_trained_minus_control": dynamics_rmse(report) - dynamics_rmse(other),
        } for name, other in (("matched_random", control), ("pca_2", pca))}
    learned_dynamics = float(np.median([dynamics_rmse(report) for report in trained]))
    learned_states = float(np.median([mean_state_rmse(report) for report in trained]))
    random_dynamics = float(np.median([dynamics_rmse(report) for report in random]))
    random_states = float(np.median([mean_state_rmse(report) for report in random]))
    benefit = {"median_dynamics_at_least_5_percent_below_pca": learned_dynamics <= .95 * dynamics_rmse(pca),
               "median_dynamics_at_least_5_percent_below_matched_random": learned_dynamics <= .95 * random_dynamics,
               "median_mean_state_rmse_no_worse_than_pca": learned_states <= mean_state_rmse(pca),
               "median_mean_state_rmse_no_worse_than_matched_random": learned_states <= random_states}
    count = sum(item["useful"] for item in per_seed.values())
    return {"usefulness_by_seed": per_seed, "useful_seed_count": count, "compact_usefulness_signal": count >= 2,
            "paired_differences_negative_favors_training": paired,
            "learning_benefit_criteria": benefit, "jepa_specific_benefit_threshold_met": all(benefit.values()),
            "median_trained_12w_conditional_rmse_bp": learned_dynamics,
            "median_random_12w_conditional_rmse_bp": random_dynamics,
            "pca_12w_conditional_rmse_bp": dynamics_rmse(pca),
            "median_trained_mean_state_rmse": learned_states, "median_random_mean_state_rmse": random_states,
            "pca_mean_state_rmse": mean_state_rmse(pca)}


def weight_hash(encoder):
    digest = hashlib.sha256()
    for name, tensor in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def compact(report):
    return {"state_rmse": {name: state_rmse(report, name) for name in ("fundamental", "liquidity")},
            "balanced_accuracy": report["mechanism_discrimination"]["balanced_accuracy"],
            "conditional_12w_rmse_bp": dynamics_rmse(report),
            "collapse": report["embedding_diagnostics"]["flagged_near_collapse"]}


def run():
    if RESULT.exists() or ARTIFACTS.exists():
        raise SystemExit("Refusing additional training/test runs: EXP-002 record/artifacts already exist.")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit the implementation/protocol before EXP-002.")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {"experiment": "EXP-002", "frozen_implementation_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "platform": platform.system(), "machine": platform.machine(), "device": "cpu",
                        "training_dtype": "float32", "torch_threads": torch.get_num_threads(),
                        "interop_threads": torch.get_num_interop_threads(), "deterministic_algorithms": True},
        "protocol": {"roots": {"train": 101, "validation": 102, "fresh_test": 107},
                     "history_counts": [350, 75, 75], "observations_per_history": 100,
                     "origins": [3, 87], "origins_per_history": 85, "horizons": list(HORIZONS),
                     "context": "t-3..t", "training_target": "t+1..t+4, disjoint future observations",
                     "channel_scaling": "all train observations, ddof=0, exact zero SD -> 1",
                     "encoder": "12 -> Linear(32) -> GELU -> Linear(2)",
                     "predictor": "2 -> Linear(32) -> GELU -> Linear(2)",
                     "ema_after_each_step": .99, "seeds": list(TRAINING_SEEDS), "epochs": 20,
                     "batch": 256, "partial_batch": "included", "optimizer": "AdamW",
                     "learning_rate": .001, "weight_decay": .0001, "betas": [.9, .999], "epsilon": 1e-8,
                     "foreach": False, "shuffle": "separate CPU torch.Generator seeded with the same run seed",
                     "loss": "mean latent MSE + 1*mean relu(1-sqrt(population variance+1e-4)) + .1*offdiag(sample covariance)^2 sum / 2",
                     "inference": "final frozen online encoder; context only; no EMA/predictor rollouts",
                     "probe_fits": "existing train-only scaled affine OLS; forecasts on observations, state labels diagnostic-only",
                     "pca": "2 components, float64 NumPy SVD, train context centering, no whitening; largest loading positive",
                     "collapse": "min population SD < .1 OR min/max population covariance eigenvalue ratio < .01",
                     "usefulness": "at least 2/3 seeds: both state RMSE <=1.25*raw probe, BA>=.95, 12w conditional RMSE<=1.25*raw OLS, no test collapse",
                     "learning_benefit": "median 12w conditional RMSE >=5% below PCA and matched-random median, median per-seed mean state RMSE no worse than either control"},
        "test_root_status": "107 not generated/inspected; 103 excluded from this experiment",
        "training_runs": []}

    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()  # Ledger prevents accidental restarts, including after a failed seed.
    try:
        train = generate_histories(350, 100, seed=101)
        encoders, scalers, train_embeddings = {}, {}, {}
        for seed in TRAINING_SEEDS:
            record = {"seed": seed, "status": "started", "epoch_losses": [],
                      "started_at_experiment_seconds": perf_counter() - started}
            result["training_runs"].append(record)
            save()

            def on_epoch(epoch):
                record["epoch_losses"].append(epoch)
                save()
                if epoch["epoch"] in (1, 5, 10, 15, 20):
                    print(f"seed={seed} epoch={epoch['epoch']} loss={epoch['total']:.6f}", flush=True)

            candidate = train_cpu(train.observations, seed, on_epoch)
            ARTIFACTS.mkdir(parents=True, exist_ok=True)
            checkpoint = ARTIFACTS / f"seed-{seed}.npz"
            arrays = {f"initial__{name}": value.detach().numpy() for name, value in candidate.random_encoder.state_dict().items()}
            arrays.update({f"final__{name}": value.detach().numpy() for name, value in candidate.encoder.state_dict().items()})
            np.savez_compressed(checkpoint, **arrays, channel_mean=candidate.scaler.mean, channel_scale=candidate.scaler.scale)
            record.update({"status": "complete", "elapsed_training_seconds": candidate.elapsed_seconds,
                           "optimizer_steps": candidate.optimizer_steps, "parameter_counts": candidate.parameter_counts,
                           "checkpoint": str(checkpoint.relative_to(ROOT)),
                           "initial_encoder_hash": weight_hash(candidate.random_encoder),
                           "final_encoder_hash": weight_hash(candidate.encoder)})
            for family, encoder in (("jepa", candidate.encoder), ("random", candidate.random_encoder)):
                name = f"{family}_{seed}"
                encoders[name], scalers[name] = encoder, candidate.scaler
                train_embeddings[name] = encode_context(encoder, train.observations, candidate.scaler)
            save()
        result["training_summary_median_range"] = median_range([
            {"elapsed_training_seconds": record["elapsed_training_seconds"],
             "final_losses": {name: record["epoch_losses"][-1][name]
                              for name in ("total", "prediction", "variance", "covariance")}}
            for record in result["training_runs"]])
        scaler = ChannelScaler.fit(train.observations)
        pca = PCA2.fit(context_features(train.observations, scaler))
        train_embeddings["pca_2"] = pca.encode(context_features(train.observations, scaler))
        result["pca"] = {"train_center": pca.center.tolist(), "components": pca.components.tolist(),
                         "channel_mean": scaler.mean.tolist(), "channel_scale": scaler.scale.tolist()}
        frozen_hashes = {name: weight_hash(encoder) for name, encoder in encoders.items()}
        forecasts = {name: fit_forecast_readouts(z, train.observations) for name, z in train_embeddings.items()}
        state_probes = {name: fit_affine_ols(z.reshape(-1, 2), train.evaluation_only_states[:, ORIGINS].reshape(-1, 2))
                        for name, z in train_embeddings.items()}
        assert frozen_hashes == {name: weight_hash(encoder) for name, encoder in encoders.items()}
        result["encoders_unchanged_during_readout_fitting"] = True
        result["train_embedding_diagnostics"] = {name: embedding_diagnostics(z) for name, z in train_embeddings.items()}
        result["train_embedding_seed_median_range"] = {
            family: median_range([result["train_embedding_diagnostics"][f"{family}_{seed}"] for seed in TRAINING_SEEDS])
            for family in ("jepa", "random")}
        raw_models = fit_linear_forecasters(train.observations)
        raw_probes = fit_evaluation_probes(train.observations, train.evaluation_only_states)

        def evaluate(histories):
            references, _ = evaluate_split(histories, raw_models, raw_probes)
            embeddings = {name: encode_context(encoder, histories.observations, scalers[name]) for name, encoder in encoders.items()}
            embeddings["pca_2"] = pca.encode(context_features(histories.observations, scaler))
            reports = {name: representation_report(z, histories, forecasts[name], state_probes[name])
                       for name, z in embeddings.items()}
            return {"references": references, "representations": reports,
                    "seed_median_range": {family: median_range([reports[f"{family}_{seed}"] for seed in TRAINING_SEEDS])
                                          for family in ("jepa", "random")}}

        result["validation"] = evaluate(generate_histories(75, 100, seed=102))
        result["all_choices_frozen_before_test"] = True
        save()
        print("Validation complete before test generation:", flush=True)
        print(json.dumps({name: compact(report) for name, report in result["validation"]["representations"].items()}, indent=2), flush=True)
        result["test_root_status"] = "107 inspected; all seeds/controls evaluated once; subsequent use is reused benchmark"
        save()
        result["test"] = evaluate(generate_histories(75, 100, seed=107))
        result["decisions"] = decisions(result["test"])
        result["elapsed_experiment_seconds_excluding_imports"] = perf_counter() - started
        result["status"] = "complete: exactly three fixed runs; retained regardless of decisions"
        save()
        print("Fresh-test results:")
        print(json.dumps({name: compact(report) for name, report in result["test"]["representations"].items()}, indent=2))
        print(json.dumps(result["decisions"], indent=2))
    except Exception as error:
        result["status"] = "failed; retained without retuning or restarting"
        result["failure"] = repr(error)
        result["elapsed_experiment_seconds_excluding_imports"] = perf_counter() - started
        for record in result["training_runs"]:
            if record["status"] == "started":
                record["status"], record["failure"] = "failed", repr(error)
                record["elapsed_training_seconds"] = perf_counter() - started - record["started_at_experiment_seconds"]
        save()
        raise


if __name__ == "__main__":
    run()

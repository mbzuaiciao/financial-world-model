"""EXP-003: two fixed RRR fits, no JEPA training, one fresh test evaluation.

Commit the code/protocol first, then uv run python scripts/run_reduced_rank.py.
All prior code/checkpoints are read-only; existing results prevent a silent rerun.
"""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from financial_world_model.baselines import ORIGINS, fit_affine_ols, fit_linear_forecasters
from financial_world_model.jepa import (
    TRAINING_SEEDS, ChannelScaler, PCA2, TemporalJEPA, context_features, embedding_diagnostics, encode_context,
)
from financial_world_model.reduced_rank import ReducedRank2
from financial_world_model.simulator import generate_histories
from run_baselines import evaluate_split, fit_evaluation_probes
from run_jepa import compact, fit_forecast_readouts, median_range, representation_report, state_rmse, weight_hash


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs/exp-003-results.json"
PRIOR_RESULT = ROOT / "docs/exp-002-results.json"
RRR_TARGETS = {"rrr_four_week": 4, "rrr_one_week": 1}


def target_features(observations, scaler, weeks):
    if weeks not in (1, 4):
        raise ValueError("EXP-003 permits only next-week and next-four-week targets")
    block = np.stack([observations[:, t+1:t+1+weeks] for t in ORIGINS], axis=1)
    return scaler.transform(block).reshape(-1, 3 * weeks)


def load_frozen_jepa(path, expected_hash, train_scaler):
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as checkpoint:
        scaler = ChannelScaler(checkpoint["channel_mean"].copy(), checkpoint["channel_scale"].copy())
        if not (np.array_equal(scaler.mean, train_scaler.mean) and np.array_equal(scaler.scale, train_scaler.scale)):
            raise ValueError("Stored JEPA scaler does not match the train-only channel scaler")
        encoder = TemporalJEPA().encoder.float().cpu()
        state = {key[len("final__"):]: torch.from_numpy(checkpoint[key].copy())
                 for key in checkpoint.files if key.startswith("final__")}
        encoder.load_state_dict(state, strict=True)
    encoder.eval().requires_grad_(False)
    actual = weight_hash(encoder)
    if actual != expected_hash:
        raise ValueError("Frozen JEPA encoder does not match the EXP-002 recorded hash")
    return encoder, scaler, {"checkpoint_sha256": file_hash, "final_encoder_hash": actual,
                             "train_scaler_agrees_exactly": True, "retrained": False}


def usefulness(report, references):
    raw = references["state_inference"]["probe_four_observations_supervised"]
    ratios = {name: state_rmse(report, name) / raw[name]["rmse_state_units"]
              for name in ("fundamental", "liquidity")}
    response_ratio = (report["conditional_spread_response_rmse_bp"]["12"]
                      / references["conditional_spread_response_rmse_bp"]["linear_ols"]["12"])
    criteria = {"each_state_rmse_within_1_25_raw_probe": all(r <= 1.25 for r in ratios.values()),
                "balanced_accuracy_at_least_0_95": report["mechanism_discrimination"]["balanced_accuracy"] >= .95,
                "conditional_12w_rmse_within_1_25_raw_ols": response_ratio <= 1.25,
                "no_standardized_test_collapse": not report["embedding_diagnostics"]["flagged_near_collapse"]}
    return {"criteria": criteria, "useful": all(criteria.values()), "state_rmse_ratios_to_raw_probe": ratios,
            "conditional_12w_rmse_ratio_to_raw_ols": response_ratio}


def paired_liquidity_bootstrap(rrr_errors, jepa_errors):
    """Same 75 histories for RRR and each of three seeds in every draw."""
    if rrr_errors.shape != (75, 85) or jepa_errors.shape != (3, 75, 85):
        raise ValueError("Expected RRR (75,85) and JEPA (3,75,85) paired errors")
    rrr_sse, jepa_sse = np.sum(rrr_errors**2, axis=1), np.sum(jepa_errors**2, axis=2)
    indices = np.random.Generator(np.random.PCG64(109)).integers(0, 75, size=(2000, 75))
    rrr_rmse = np.sqrt(rrr_sse[indices].sum(axis=1) / (75 * 85))
    seed_rmse = np.sqrt(jepa_sse[:, indices].sum(axis=2) / (75 * 85))
    median_jepa = np.median(seed_rmse, axis=0)  # Recompute the seed median WITHIN each draw.
    reduction = (median_jepa - rrr_rmse) / median_jepa
    point = 1 - np.sqrt(rrr_sse.sum() / (75 * 85)) / np.median(np.sqrt(jepa_sse.sum(axis=1) / (75 * 85)))
    interval = np.quantile(reduction, [.025, .975], method="linear")
    return {"relative_liquidity_rmse_reduction_vs_median_jepa": float(point),
            "percentile_95_interval": interval.tolist(), "interval_contains_zero": bool(interval[0] <= 0 <= interval[1]),
            "seed_root": 109, "replicates": 2000, "history_count": 75, "origins_retained_per_history": 85,
            "resampling": "paired whole histories; pooled RMSE per seed/model, then seed median per draw",
            "quantile_method": "linear", "unit": "fraction"}


def comparisons(test, bootstrap):
    reps, refs = test["representations"], test["references"]
    gates = {name: usefulness(reps[name], refs) for name in RRR_TARGETS}
    jepa_gates = {str(seed): usefulness(reps[f"jepa_{seed}"], refs) for seed in TRAINING_SEEDS}
    raw = {"fundamental_state_rmse": refs["state_inference"]["probe_four_observations_supervised"]["fundamental"]["rmse_state_units"],
           "liquidity_state_rmse": refs["state_inference"]["probe_four_observations_supervised"]["liquidity"]["rmse_state_units"],
           "conditional_12w_rmse_bp": refs["conditional_spread_response_rmse_bp"]["linear_ols"]["12"]}

    def metrics(rep):
        return {"fundamental_state_rmse": state_rmse(rep, "fundamental"),
                "liquidity_state_rmse": state_rmse(rep, "liquidity"),
                "conditional_12w_rmse_bp": rep["conditional_spread_response_rmse_bp"]["12"]}

    controls = {name: metrics(reps[name]) for name in [*(f"jepa_{s}" for s in TRAINING_SEEDS), "pca_2"]}
    controls["raw_four_observation_probe_and_ols_forecast"] = raw
    differences = {name: {control: {metric: {
        "absolute_model_minus_reference": metrics(reps[name])[metric] - value,
        "relative_reduction_positive_favors_rrr": 1 - metrics(reps[name])[metric] / value,
    } for metric, value in values.items()} for control, values in controls.items()} for name in RRR_TARGETS}
    one, four = reps["rrr_one_week"], reps["rrr_four_week"]
    horizon = {metric: {"one_week_minus_four_week": value - metrics(four)[metric],
                        "relative_reduction_with_one_week": 1 - value / metrics(four)[metric]}
               for metric, value in metrics(one).items()}
    horizon["one_week_reduces_liquidity_rmse"] = state_rmse(one, "liquidity") < state_rmse(four, "liquidity")
    horizon["conditional_response_differences_all_horizons_bp"] = {
        h: one["conditional_spread_response_rmse_bp"][h] - four["conditional_spread_response_rmse_bp"][h]
        for h in ("1", "4", "12")}
    reduction = bootstrap["relative_liquidity_rmse_reduction_vs_median_jepa"]
    return {"rrr_usefulness": gates, "frozen_jepa_usefulness_on_108": jepa_gates,
            "frozen_jepa_liquidity_deficit_seed_count": sum(
                item["state_rmse_ratios_to_raw_probe"]["liquidity"] > 1.25 for item in jepa_gates.values()),
            "primary_four_week_useful_and_reduction_at_least_20_percent": gates["rrr_four_week"]["useful"] and reduction >= .20,
            "improvement_uncertain_interval_contains_zero": bootstrap["interval_contains_zero"],
            "paired_same_split_absolute_relative_differences": differences,
            "secondary_horizon_comparison_not_alternative_primary_route": horizon}


def run():
    if RESULT.exists():
        raise SystemExit("Refusing to overwrite EXP-003; fresh test 108 may already be inspected.")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit EXP-003 implementation/protocol before running.")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {"experiment": "EXP-003", "frozen_implementation_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "platform": platform.system(), "machine": platform.machine(), "device": "cpu",
                        "rrr_dtype": "float64", "checkpoint_inference_dtype": "float32", "torch_threads": 1,
                        "interop_threads": 1, "deterministic_algorithms": True},
        "protocol": {"roots": {"train": 101, "validation": 102, "fresh_test": 108},
                     "histories": [350, 75, 75], "observations_per_history": 100, "origins_inclusive": [3, 87],
                     "context": "t-3..t", "horizons": [1, 4, 12], "rank": 2,
                     "primary_target": "standardized t+1..t+4", "secondary_target": "standardized t+1",
                     "scaling": "EXP-002 channel mean/SD over all train observations, ddof=0, zero SD->1",
                     "rrr": "train-centered lstsq rcond=None; top 2 right singular vectors of fitted outputs; W=B V2",
                     "sign": "largest-magnitude target loading positive", "embedding_scale": "own train component SD, zero->1",
                     "usefulness": "both state RMSE<=1.25 raw probe; BA>=.95; conditional 12w RMSE<=1.25 raw OLS; no standardized test collapse",
                     "collapse": "min SD<.1 or min/max population covariance eigenvalue ratio<.01",
                     "primary_contrast": "four-week RRR useful AND liquidity RMSE reduction>=20% vs median frozen JEPA",
                     "bootstrap": "2000 paired whole-history draws, PCG64 root 109, recompute seed median each draw"},
        "test_root_status": "108 not generated; roots 103/107 excluded", "rrr_fits": {}, "checkpoint_verification": {}}

    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    try:
        train = generate_histories(350, 100, seed=101)
        scaler = ChannelScaler.fit(train.observations)
        x_train = context_features(train.observations, scaler)
        result["channel_scaler"] = {"mean": scaler.mean.tolist(), "scale": scaler.scale.tolist()}
        models, encoders, stored_scalers, train_embeddings = {}, {}, {}, {}
        for name, weeks in RRR_TARGETS.items():
            fit_start = perf_counter()
            y_train = target_features(train.observations, scaler, weeks)
            model = ReducedRank2.fit(x_train.reshape(-1, 12), y_train)
            models[name] = model
            train_embeddings[name] = model.encode(x_train)
            result["rrr_fits"][name] = {
                "target_weeks": weeks, "elapsed_fit_seconds": perf_counter() - fit_start,
                "coefficient_rank": int(np.linalg.matrix_rank(model.encoder @ model.decoder)),
                "encoder_rank": int(np.linalg.matrix_rank(model.encoder)),
                "fitted_output_singular_values": model.fitted_output_singular_values.tolist(),
                "x_mean": model.x_mean.tolist(), "y_mean": model.y_mean.tolist(),
                "encoder": model.encoder.tolist(), "decoder": model.decoder.tolist(),
                "embedding_train_sd": model.embedding_scale.tolist(),
                "unconstrained_train_sse": model.unconstrained_train_sse,
                "train_direct_target_objective": model.objective(x_train.reshape(-1, 12), y_train),
                "train_embedding_raw": embedding_diagnostics(model.raw_encode(x_train)),
                "train_embedding_standardized": embedding_diagnostics(train_embeddings[name])}
            save()
        prior = json.loads(PRIOR_RESULT.read_text())
        for run_record in prior["training_runs"]:
            seed = run_record["seed"]
            name, path = f"jepa_{seed}", ROOT / run_record["checkpoint"]
            encoder, stored, verification = load_frozen_jepa(path, run_record["final_encoder_hash"], scaler)
            verification["path"] = run_record["checkpoint"]
            result["checkpoint_verification"][name] = verification
            encoders[name], stored_scalers[name] = encoder, stored
            train_embeddings[name] = encode_context(encoder, train.observations, stored)
        if set(encoders) != {f"jepa_{seed}" for seed in TRAINING_SEEDS}:
            raise ValueError("Expected the three existing EXP-002 final encoders")
        pca = PCA2.fit(x_train)
        train_embeddings["pca_2"] = pca.encode(x_train)
        result["pca"] = {"train_center": pca.center.tolist(), "components": pca.components.tolist()}
        forecasts = {name: fit_forecast_readouts(z, train.observations) for name, z in train_embeddings.items()}
        probes = {name: fit_affine_ols(z.reshape(-1, 2), train.evaluation_only_states[:, ORIGINS].reshape(-1, 2))
                  for name, z in train_embeddings.items()}
        result["train_embedding_diagnostics"] = {name: embedding_diagnostics(z) for name, z in train_embeddings.items()}
        raw_models, raw_probes = fit_linear_forecasters(train.observations), fit_evaluation_probes(
            train.observations, train.evaluation_only_states)

        def evaluate(histories):
            x = context_features(histories.observations, scaler)
            embeddings = {name: model.encode(x) for name, model in models.items()}
            embeddings.update({name: encode_context(encoder, histories.observations, stored_scalers[name])
                               for name, encoder in encoders.items()})
            embeddings["pca_2"] = pca.encode(x)
            references, _ = evaluate_split(histories, raw_models, raw_probes)
            reports = {name: representation_report(z, histories, forecasts[name], probes[name])
                       for name, z in embeddings.items()}
            for name, model in models.items():
                reports[name]["raw_embedding_diagnostics"] = embedding_diagnostics(model.raw_encode(x))
            liquidity_errors = {name: probes[name].predict(z)[..., 1] - histories.evaluation_only_states[:, ORIGINS, 1]
                                for name, z in embeddings.items()}
            return {"references": references, "representations": reports,
                    "frozen_jepa_seed_median_range": median_range([reports[f"jepa_{s}"] for s in TRAINING_SEEDS])}, liquidity_errors

        validation = generate_histories(75, 100, seed=102)
        result["validation"], _ = evaluate(validation)
        for name, model in models.items():
            result["rrr_fits"][name]["validation_direct_target_objective"] = model.objective(
                context_features(validation.observations, scaler).reshape(-1, 12),
                target_features(validation.observations, scaler, RRR_TARGETS[name]))
        result["all_choices_frozen_before_test"] = True
        save()
        print("Validation saved before fresh-test generation:", flush=True)
        print(json.dumps({name: compact(rep) for name, rep in result["validation"]["representations"].items()}, indent=2), flush=True)
        result["test_root_status"] = "108 inspected; one fixed evaluation; future use is reused benchmark"
        save()
        result["test"], errors = evaluate(generate_histories(75, 100, seed=108))
        result["paired_liquidity_bootstrap"] = paired_liquidity_bootstrap(
            errors["rrr_four_week"], np.stack([errors[f"jepa_{s}"] for s in TRAINING_SEEDS]))
        result["decisions"] = comparisons(result["test"], result["paired_liquidity_bootstrap"])
        for name, encoder in encoders.items():
            verification = result["checkpoint_verification"][name]
            if (weight_hash(encoder) != verification["final_encoder_hash"] or hashlib.sha256(
                    (ROOT / verification["path"]).read_bytes()).hexdigest() != verification["checkpoint_sha256"]):
                raise ValueError("Frozen JEPA weights/checkpoint changed during comparison")
        result["checkpoints_and_encoder_weights_unchanged"] = True
        result["elapsed_experiment_seconds_excluding_imports"] = perf_counter() - started
        result["status"] = "complete; exactly two RRR fits, zero JEPA training, retained regardless of signal"
        save()
        print("Fresh-test results:")
        print(json.dumps({name: compact(rep) for name, rep in result["test"]["representations"].items()}, indent=2))
        print(json.dumps({"bootstrap": result["paired_liquidity_bootstrap"], "decisions": result["decisions"]}, indent=2))
    except Exception as error:
        result["status"], result["failure"] = "failed; retained without retuning or rerunning", repr(error)
        result["elapsed_experiment_seconds_excluding_imports"] = perf_counter() - started
        save()
        raise


if __name__ == "__main__":
    run()

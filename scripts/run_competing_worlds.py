"""EXP-013: three fixed candidates, three validations/tests, one bootstrap."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from financial_world_model import simulator, coupled_world, threshold_world
from financial_world_model.baselines import HORIZONS
from financial_world_model.competing_worlds import Candidate, CANDIDATES, predict, practical_gate, history_bootstrap
from financial_world_model.reliability_monitor import MONITORED_ORIGINS, spearman
from financial_world_model.sample_efficiency import require_finite_arrays
from run_baselines import CHANNELS, error_metrics
from run_reliability_monitor import conditional_truth, model_parameters, parameter_hash

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'docs/exp-013-results.json'
WORLDS = {'A': simulator, 'B': coupled_world, 'C': threshold_world}
PROTOCOL = {
    'training_roots_A_B_C': [142, 143, 144], 'training_histories_per_world': 350,
    'validation_roots_A_B_C': [145, 146, 147], 'test_roots_A_B_C': [148, 149, 150],
    'evaluation_histories_per_world': 75, 'observations_per_history': 100, 'C_burn_in': 400,
    'training_origins_inclusive': [3, 87], 'latent_transition_origins_inclusive': [3, 86],
    'forecast_origins_inclusive': [15, 87], 'horizons': [1, 4, 12],
    'fit': 'one unchanged fit_budget per world; C additionally existing quadratic transition and centered latent residual covariance',
    'scoring_covariance': 'one centered native three-channel population covariance per candidate; own training k3..87',
    'scoring_density': 'zero-mean Gaussian; Cholesky/logdet/solve; no residual mean correction or covariance tuning',
    'weights': 'equal priors; exp(SUM log scores k=t-12..t-1) normalized by stable log-sum-exp',
    'forecast': 'same origin weights at every horizon; A/B affine, C Gaussian closure; h-1 transitions then predictive readout; P0=0',
    'practical_gate': 'weighted h12 <=.95 A AND <=.95 equal in BOTH B/C; <=1.05 A in A; finite everywhere',
    'reference': 'label_assisted_selection selects trained candidate by evaluation world; no true-state forecast',
    'bootstrap_root': 151, 'bootstrap_draws': 2000,
    'bootstrap_contrast': 'equal-world mean of B/C h12 conditional relative RMSE reductions weighted vs equal; independent histories by world, paired methods',
    'validation_role': 'descriptive only; no selection, calibration, tuning or adaptation',
    'failure_policy': 'retain failures; no overwrite/replacement; fit failure stops, split failure retained and remaining fixed splits continue'}
LIMITATIONS = [
    'closed candidate set contains trained examples of every evaluation world; no unseen-law evidence',
    'candidate training identities supplied by design; evaluation labels used only for scoring/reference',
    'unequal affine/quadratic classes and training distributions confound attribution to structural laws',
    'approximate zero-mean Gaussian one-step scoring densities and overlapping windows; weights are not calibrated Bayesian posterior probabilities',
    'one-step likelihood need not select the best long-horizon candidate; finite-sample mixtures may beat individual candidates',
    'stationary marginal distributions also change; no change point, adaptation, causal discovery or changed-law identification',
    'Gaussian closure, iid encoded residuals, supplied rank, informative proxies and finite C burn-in are approximations/constraints',
    'hidden true-state conditional expectation is scoring only; realized error includes future innovation/measurement noise',
    'bootstrap conditions on fixed fits/worlds; excludes training, parameter and candidate-set uncertainty',
    'synthetic results do not establish causal, intervention, portfolio or real-market validity',
    'single local CPU run cost excluding imports, no controlled benchmark or peak-memory measurement']


def candidate_record(candidate):
    return {'model': model_parameters(candidate.model), 'scoring_covariance': candidate.covariance.tolist(),
            'quadratic_transition': ({k: v.tolist() for k, v in vars(candidate.quadratic).items()}
                                     if candidate.quadratic is not None else None),
            'latent_innovation_covariance': candidate.V.tolist() if candidate.V is not None else None}


def summary(values):
    require_finite_arrays(values)
    return {'mean': float(values.mean()), 'population_sd': float(values.std()),
            'minimum': float(values.min()), 'maximum': float(values.max()),
            'quantiles': {str(p): float(np.quantile(values, p, method='linear')) for p in (0, .05, .25, .5, .75, .95, 1)}}


def evaluate(histories, world, candidates):
    forecasts, weights, entropy, logs, sums, diagnostics = predict(histories.observations, candidates)
    # All candidate/mixture predictions and weights exist before labels or world selection.
    forecasts['label_assisted_selection'] = forecasts[world]
    states = histories.evaluation_only_states[:, MONITORED_ORIGINS]
    report = {'all_finite': True, 'failure_count': 0, 'histories': len(histories.observations),
              'origins_per_history': 73, 'count': len(histories.observations)*73,
              'forecast': {}, 'conditional_spread_rmse_bp': {}, 'propagation_diagnostics': diagnostics,
              'weights': {w: summary(weights[..., j]) for j, w in enumerate(CANDIDATES)},
              'mean_correct_candidate_weight': float(weights[..., CANDIDATES.index(world)].mean()),
              'argmax_accuracy_first_tie_A_B_C': float(np.mean(np.argmax(weights, axis=-1) == CANDIDATES.index(world))),
              'entropy_nats': summary(entropy),
              'resolved_one_step_log_density': {w: summary(logs[..., j]) for j, w in enumerate(CANDIDATES)},
              'rolling_12_log_density_sum': {w: summary(sums[..., j]) for j, w in enumerate(CANDIDATES)},
              'entropy_error_spearman_within_world': {}}
    targets = {h: conditional_truth(states, h, world)[..., 0] for h in HORIZONS}
    errors = {}
    for method, predictions in forecasts.items():
        report['forecast'][method], report['conditional_spread_rmse_bp'][method] = {}, {}
        report['entropy_error_spearman_within_world'][method] = {}
        for h, prediction in predictions.items():
            realized = prediction-histories.observations[:, MONITORED_ORIGINS+h]
            conditional = prediction[..., 0]-targets[h]
            require_finite_arrays(realized, conditional)
            rmse = error_metrics(conditional)['rmse']
            report['conditional_spread_rmse_bp'][method][str(h)] = rmse
            report['forecast'][method][str(h)] = {
                'conditional_spread_rmse_bp': rmse, 'conditional_spread_bias_bp': float(conditional.mean()),
                'realized_channels': {c: error_metrics(realized[..., j]) for j, c in enumerate(CHANNELS)}}
            report['entropy_error_spearman_within_world'][method][str(h)] = {
                'absolute_conditional_spread_error': spearman(entropy, np.abs(conditional)),
                'absolute_realized_spread_error': spearman(entropy, np.abs(realized[..., 0]))}
            if h == 12:
                errors[method] = conditional
    json.dumps(report, allow_nan=False)
    return report, errors


def run():
    if RESULT.exists():
        raise SystemExit('Refusing to overwrite EXP-013 including partial/failed records; no replacement run.')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-013 implementation/protocol before scientific execution.')
    started = perf_counter()
    paths = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    result = {'experiment': 'EXP-013', 'status': 'started; no replacement run',
              'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
              'command': 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_competing_worlds.py',
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': version('torch'),
                              'pytest': version('pytest'), 'platform': platform.platform(), 'dtype': 'float64', 'device': 'local CPU'},
              'protocol': PROTOCOL, 'limitations': LIMITATIONS,
              'test_root_status': {w: f'{s} not generated' for w, s in zip(CANDIDATES, (148, 149, 150))},
              'candidates': {}, 'validation': {}, 'tests': {}, 'failures': [], 'cost_seconds': {}}
    with RESULT.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    def timed(name, function):
        clock = perf_counter()
        try:
            return function()
        finally:
            result['cost_seconds'][name] = perf_counter()-clock
    try:
        candidates = []
        for w, seed in zip(CANDIDATES, (142, 143, 144)):
            training = timed(f'train_{w}_simulation', lambda: WORLDS[w].generate_histories(350, 100, seed=seed))
            candidate, diagnostics = timed(f'candidate_{w}_fit', lambda: Candidate.fit(training.observations, nonlinear=w == 'C'))
            candidates.append(candidate)
            result['candidates'][w] = {'parameters': candidate_record(candidate), 'training_diagnostics': diagnostics}
            result['candidates'][w]['sha256'] = parameter_hash(result['candidates'][w]['parameters'])
            save()
        frozen = parameter_hash([candidate_record(c) for c in candidates])
        result['frozen_candidates_sha256'] = frozen
        result['all_fits_persisted_before_evaluation'] = True
        save()
        errors = {}
        for stage, roots in (('validation', (145, 146, 147)), ('tests', (148, 149, 150))):
            for w, seed in zip(CANDIDATES, roots):
                if stage == 'tests':
                    result['test_root_status'][w] = f'{seed} inspected; one generation/evaluation; later use benchmark only'
                    save()
                try:
                    histories = timed(f'{stage}_{w}_simulation', lambda: WORLDS[w].generate_histories(75, 100, seed=seed))
                    report, err = timed(f'{stage}_{w}_scoring', lambda: evaluate(histories, w, candidates))
                    if parameter_hash([candidate_record(c) for c in candidates]) != frozen:
                        raise ValueError('Frozen candidate parameters changed')
                    report['frozen_parameters_unchanged'] = True
                    result[stage][w] = report
                    if stage == 'tests':
                        errors[w] = err
                except Exception as error:
                    result['failures'].append({'stage': stage, 'world': w, 'root': seed, 'error': repr(error), 'replacement': False})
                    result[stage][w] = {'all_finite': False, 'failure_count': 1, 'failure': repr(error)}
                save()
            if stage == 'validation':
                result['validation_persisted_before_tests'] = True
                save()
                print(json.dumps({'validation_complete': True, 'frozen_sha256': frozen}), flush=True)
        finite_all = all(result[stage][w]['all_finite'] for stage in ('validation', 'tests') for w in CANDIDATES)
        result['practical_decision'] = practical_gate(result['tests'], finite_all)
        if all(w in errors for w in ('B', 'C')):
            try:
                result['bootstrap'] = timed('bootstrap', lambda: history_bootstrap(errors))
            except Exception as error:
                result['failures'].append({'stage': 'bootstrap', 'error': repr(error), 'replacement': False})
                result['bootstrap'] = {'available': False, 'reason': repr(error)}
        else:
            result['bootstrap'] = {'available': False, 'reason': 'required B/C contrast failed; no replacement'}
        if parameter_hash([candidate_record(c) for c in candidates]) != frozen:
            raise ValueError('Frozen parameters changed after evaluation')
        result['all_parameters_unchanged_after_evaluation'] = True
        result['failure_count'] = len(result['failures'])
        result['status'] = 'complete; all outcomes including failures retained; no tuning or rerun'
        result['elapsed_seconds_excluding_imports'] = perf_counter()-started
        save()
        print(json.dumps({'decision': result['practical_decision'], 'bootstrap': result['bootstrap']}, indent=2))
    except Exception as error:
        result.update(status='failed; retained without rerun', failure=repr(error),
                      practical_decision=practical_gate({}, False), elapsed_seconds_excluding_imports=perf_counter()-started)
        result['failures'].append({'stage': 'run', 'error': repr(error), 'replacement': False})
        result['failure_count'] = len(result['failures'])
        save()
        raise


if __name__ == '__main__':
    run()

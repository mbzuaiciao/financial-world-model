"""EXP-019: one frozen adaptive-penalty exercise, NumPy/stdlib CPU only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np

import run_learned_gradient_flow as endpoints
import run_misspecified_gradient_flow as worlds

ROOT = 20261215
LAMBDAS = (0.0, 0.01, 0.1, 1.0, 10.0, 'hard')
RESULT = Path(__file__).resolve().parents[1] / 'docs/exp-019-results.json'
COMMAND = 'UV_CACHE_DIR=/private/tmp/fwm-uv-cache uv run python scripts/run_adaptive_soft_constraints.py'


def label(strength):
    return 'hard' if strength == 'hard' else f'{strength:g}'


def snapshot_hash(x, y):
    return hashlib.sha256(str(x.shape).encode()+x.tobytes()+y.tobytes()).hexdigest()


def profile_choice(losses, n, strength, grid):
    """One objective matrix, with row-sized penalty temporaries; exact grid search."""
    if strength == 'hard':
        total = losses.sum(axis=1)
        i = int(np.argmin(total))
        return i, i, float(total[i]/n), int(np.count_nonzero(total == total[i]))
    if strength == 0:
        i, j = (int(k) for k in np.argmin(losses, axis=0))
        ties = int(np.count_nonzero(losses[:, 0] == losses[i, 0]) * np.count_nonzero(losses[:, 1] == losses[j, 1]))
        return i, j, float((losses[i, 0]+losses[j, 1])/n), ties
    # Broadcast the unpenalized SSE sums, then add each row's penalty in place.
    objective = np.add(losses[:, 0, None], losses[None, :, 1])
    objective /= n
    squared_grid = grid**2
    for i in range(grid.size):
        penalty_row = squared_grid-squared_grid[i]
        penalty_row *= penalty_row
        penalty_row *= strength
        objective[i] += penalty_row
    i, j = (int(k) for k in np.unravel_index(np.argmin(objective), objective.shape))
    value = float(objective[i, j])
    ties = int(np.count_nonzero(objective == value))
    del objective
    return i, j, value, ties


def fit_candidate(x0, x1, strength):
    """Only observed training snapshots and a predeclared penalty enter."""
    n = len(x0)
    intercept, losses = endpoints.profile(x0/endpoints.UNITS, x1/endpoints.UNITS)
    i, j, value, ties = profile_choice(losses, n, strength, endpoints.G)
    if strength in (0, 'hard'):
        name = 'independent' if strength == 0 else 'structured'
        model = dict(endpoints.fit(x0, x1)[name])
    else:
        model = {'a_m': float(endpoints.G[i]), 'a_v': float(endpoints.G[j]**2),
                 'b': float(intercept[i, 0]), 'c': float(intercept[j, 1]),
                 'grid_indices_zero_based': [i, j],
                 'objective_sse': float(losses[i, 0]+losses[j, 1]),
                 'boundary_hits': {'mean_slope': i in (0, len(endpoints.G)-1),
                                   'variance_slope': j in (0, len(endpoints.G)-1),
                                   'c_floor': bool(intercept[j, 1] == endpoints.FLOOR)}}
    model.update({'lambda': label(strength), 'constraint_residual': model['a_v']-model['a_m']**2,
                  'objective_per_ensemble': value, 'slope_tie_count': ties,
                  'fitting_sample_count': n, 'training_snapshot_sha256': snapshot_hash(x0, x1),
                  'profile_minimum_indices': [i, j]})
    return model


def select_adaptive(x0, x1):
    """Fixed four-fold CV. No world labels, hidden coefficients or test arguments."""
    n = len(x0)
    indices = np.arange(n)
    candidates = {label(s): {'folds': []} for s in LAMBDAS}
    partition = []
    for fold in range(4):
        validation = indices[indices % 4 == fold]
        train = indices[indices % 4 != fold]
        partition.append((train, validation))
        for strength in LAMBDAS:
            model = fit_candidate(x0[train], x1[train], strength)
            prediction = (x0[validation]/endpoints.UNITS)*np.array([model['a_m'], model['a_v']])+np.array([model['b'], model['c']])
            errors = np.sum((prediction-x1[validation]/endpoints.UNITS)**2, axis=1)
            candidates[label(strength)]['folds'].append({
                'fold': fold, 'training_indices': train.tolist(), 'validation_indices': validation.tolist(),
                'fit': model, 'validation_squared_errors': errors.tolist(), 'fold_mean_error': float(np.mean(errors))})
    for candidate in candidates.values():
        candidate['mean_validation_error'] = sum(sum(f['validation_squared_errors']) for f in candidate['folds'])/n
    scores = [candidates[label(s)]['mean_validation_error'] for s in LAMBDAS]
    selected = int(np.argmin(scores))  # Weakest in the listed order wins exact ties.
    final = fit_candidate(x0, x1, LAMBDAS[selected])  # Sole selected full-budget refit.
    tied = [label(s) for s, score in zip(LAMBDAS, scores) if score == scores[selected]]
    predicted = (x0/endpoints.UNITS)*np.array([final['a_m'], final['a_v']])+np.array([final['b'], final['c']])
    direct_sse = float(np.sum((predicted-x1/endpoints.UNITS)**2))
    expected_value = direct_sse/n
    if LAMBDAS[selected] != 'hard':
        expected_value += LAMBDAS[selected]*final['constraint_residual']**2
    audit = {
        'fold_partition_disjoint': all(not set(t).intersection(v) and sorted([*t, *v]) == list(range(n)) for t, v in partition),
        'fold_coverage_once_per_candidate': all(sorted(i for f in c['folds'] for i in f['validation_indices']) == list(range(n)) for c in candidates.values()),
        'fold_fit_training_identity': all(f['fit']['training_snapshot_sha256'] == snapshot_hash(x0[f['training_indices']], x1[f['training_indices']]) for c in candidates.values() for f in c['folds']),
        'fold_fit_bounds_and_profile_indices': all(0 < f['fit']['a_m'] < 1 and 0 < f['fit']['a_v'] < 1 and f['fit']['c'] >= endpoints.FLOOR
                                                    and f['fit']['grid_indices_zero_based'] == f['fit']['profile_minimum_indices']
                                                    for c in candidates.values() for f in c['folds']),
        'selected_first_minimum': selected == scores.index(min(scores)),
        'refit_full_budget_identity': final['fitting_sample_count'] == n and final['training_snapshot_sha256'] == snapshot_hash(x0, x1),
        'refit_differs_from_fold_input': all(final['training_snapshot_sha256'] != f['fit']['training_snapshot_sha256'] for c in candidates.values() for f in c['folds']),
        'refit_lambda_identity': final['lambda'] == label(LAMBDAS[selected]),
        'refit_profile_indices': final['grid_indices_zero_based'] == final['profile_minimum_indices'],
        'refit_sse_identity': bool(np.isclose(direct_sse, final['objective_sse'], rtol=1e-12, atol=1e-12)),
        'refit_objective_identity': bool(np.isclose(expected_value, final['objective_per_ensemble'], rtol=1e-12, atol=1e-12))}
    return final, {'selected_lambda': label(LAMBDAS[selected]), 'selected_index': selected,
                   'lambda_tie_count': len(tied), 'tied_lambdas_in_order': tied,
                   'candidates': candidates, 'selection_candidate_fit_count': 24, 'audit': audit}


def comparison(adaptive, reference, cap):
    a, b = float(np.mean(adaptive)), float(np.mean(reference))
    defined = b != 0
    relative = [(y-x)/y if y != 0 else None for x, y in zip(adaptive, reference)]
    return {'adaptive_mean_w2_bp': a, 'reference_mean_w2_bp': b, 'allowed_ratio': cap,
            'ratio': a/b if defined else None, 'relative_regret': (a-b)/b if defined else None,
            'passed': bool(defined and a <= cap*b),
            'strict_adaptive_wins': sum(x < y for x, y in zip(adaptive, reference)),
            'paired_relative_improvements': relative,
            'paired_differences_adaptive_minus_reference_bp': [x-y for x, y in zip(adaptive, reference)],
            'median_paired_difference_bp': float(np.median(np.array(adaptive)-reference))}


def primary_gate(errors):
    m, x = errors['matched:4'], errors['misspecified:16']
    comparisons = {'matched4_vs_hard': comparison(m['adaptive'], m['structured'], 1.10),
                   'matched4_vs_independent': comparison(m['adaptive'], m['independent'], .90),
                   'misspecified16_vs_independent': comparison(x['adaptive'], x['independent'], 1.10),
                   'misspecified16_vs_hard': comparison(x['adaptive'], x['structured'], .90)}
    matched = comparisons['matched4_vs_hard']['passed'] and comparisons['matched4_vs_independent']['passed']
    mismatch = comparisons['misspecified16_vs_independent']['passed'] and comparisons['misspecified16_vs_hard']['passed']
    return {'comparisons': comparisons, 'matched_retention_passed': matched,
            'misspecified_mitigation_passed': mismatch, 'passed': matched and mismatch,
            'decision': 'GO for this synthetic joint criterion only' if matched and mismatch else 'NO-GO for joint retention/mitigation criterion',
            'endpoint_ordering': {'matched4_hard_strictly_better': bool(np.mean(m['structured']) < np.mean(m['independent'])),
                                  'misspecified16_independent_strictly_better': bool(np.mean(x['independent']) < np.mean(x['structured']))}}


def deterministic_checks(check):
    worlds.deterministic_checks(lambda name, value: check('frozen:'+name, value))
    grid = endpoints.G[[0, 499, 998]]
    x = np.array([[1., .2], [2., .7], [4., 1.1]])
    y = np.array([[2., .01], [3., .02], [4.5, .03]])
    losses = []
    for a in grid:
        b = np.mean(y[:, 0]-a*x[:, 0]); c = max(endpoints.FLOOR, np.mean(y[:, 1]-a*a*x[:, 1]))
        losses.append([sum((y[:, 0]-a*x[:, 0]-b)**2), sum((y[:, 1]-a*a*x[:, 1]-c)**2)])
    losses = np.array(losses)
    for strength in LAMBDAS:
        i, j, value, _ = profile_choice(losses, len(x), strength, grid)
        brute = []
        for im, am in enumerate(grid):
            for iv, av_root in enumerate(grid):
                if strength == 'hard' and im != iv:
                    continue
                b = np.mean(y[:, 0]-am*x[:, 0]); c = max(endpoints.FLOOR, np.mean(y[:, 1]-av_root**2*x[:, 1]))
                sse = sum((y[:, 0]-am*x[:, 0]-b)**2)+sum((y[:, 1]-av_root**2*x[:, 1]-c)**2)
                objective = sse/len(x)+(0 if strength == 'hard' else strength*(av_root**2-am**2)**2)
                brute.append((objective, im, iv))
        best = min(brute)  # Objective then lexicographic indices.
        check('toy:'+label(strength)+':brute_grid_minimum', [i, j] == list(best[1:]) and bool(np.isclose(value, best[0], rtol=1e-12, atol=1e-12)))
        ti, tj, _, ties = profile_choice(np.zeros((3, 2)), 3, strength, grid)
        check('toy:'+label(strength)+':exact_slope_tie', (ti, tj) == (0, 0) and ties == (9 if strength == 0 else 3))
        model = fit_candidate(x*endpoints.UNITS, y*endpoints.UNITS, strength)
        check('toy:'+label(strength)+':bounds', 0 < model['a_m'] < 1 and 0 < model['a_v'] < 1 and model['c'] >= endpoints.FLOOR)
        if strength in (0, 'hard'):
            original = endpoints.fit(x*endpoints.UNITS, y*endpoints.UNITS)['independent' if strength == 0 else 'structured']
            check('toy:'+label(strength)+':exact_endpoint', all(model[k] == v for k, v in original.items()))
    final, cv = select_adaptive(np.zeros((4, 2)), np.zeros((4, 2)))
    check('toy:weakest_lambda_tie', cv['selected_lambda'] == '0' and cv['lambda_tie_count'] == 6)
    check('toy:CV_and_full_refit_identity', all(cv['audit'].values()) and final['fitting_sample_count'] == 4)
    fixture = {'matched:4': {'adaptive': [0.9], 'structured': [1.], 'independent': [1.]},
               'misspecified:16': {'adaptive': [0.9], 'structured': [1.], 'independent': [1.]}}
    check('gate:inclusive_pass', primary_gate(fixture)['passed'])
    check('gate:regret_boundary', comparison([1.1], [1.], 1.1)['passed'])
    check('gate:zero_reference_fails', not comparison([0.]*10, [0.]*10, .9)['passed'])


def exercise(record, save):
    def check(name, value):
        record['checks'][name] = {'passed': bool(value)}

    deterministic_checks(check)
    record['replicates'] = []
    events, keys = [], set()
    for i in range(10):
        train_key, test_key = [ROOT, i, 0], [ROOT, i, 1]
        keys.update((tuple(train_key), tuple(test_key)))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(train_key)))
        x0, targets, draw_hash = worlds.paired_training(rng)
        wrs = {}
        for world, y in targets.items():
            budgets = {}
            for n in (4, 16):
                base = endpoints.fit(x0[:n], y[:n])
                adaptive, cv = select_adaptive(x0[:n], y[:n])
                budgets[str(n)] = {'methods': {**{name: {'fit': model} for name, model in base.items()}, 'adaptive': {'fit': adaptive}}, 'cv': cv}
                for name, value in cv['audit'].items():
                    check(f'rep{i}:{world}:n{n}:CV:{name}', value)
                if adaptive['lambda'] in ('0', 'hard'):
                    original = base['independent' if adaptive['lambda'] == '0' else 'structured']
                    check(f'rep{i}:{world}:n{n}:selected_exact_endpoint', all(adaptive[k] == v for k, v in original.items()))
            wrs[world] = {'budgets': budgets}
        events.append(f'all_selection_and_fitting_rep{i}')
        row = {'replicate': i, 'train_seed_sequence': train_key, 'test_seed_sequence': test_key,
               'train_initial_moments': x0.tolist(), 'train_next_moments_by_world': {w: y.tolist() for w, y in targets.items()},
               'common_training_draws_sha256': draw_hash, 'worlds': wrs,
               'frozen_pretest_sha256': hashlib.sha256(json.dumps(wrs, sort_keys=True).encode()).hexdigest()}
        record['replicates'].append(row)
        save()
    for row in record['replicates']:
        i = row['replicate']
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(row['test_seed_sequence'])))
        test, underlying = worlds.testing_snapshots(rng)
        events.append(f'test_rep{i}')
        row['test_initial_observed_moments'] = test.tolist()
        for world, kv in worlds.WORLDS.items():
            wr = row['worlds'][world]
            for n, cell in wr['budgets'].items():
                for name, entry in cell['methods'].items():
                    entry['metrics'] = worlds.evaluate(worlds.forecast(entry['fit'], test), underlying, kv, check, f'rep{i}:{world}:n{n}:{name}')
                errors = {name: entry['metrics']['12']['overall']['mean_w2_bp'] for name, entry in cell['methods'].items()}
                cell['h12_errors_bp'] = errors
                cell['paired_relative_improvements_adaptive'] = {name: (err-errors['adaptive'])/err if err != 0 else None for name, err in errors.items() if name != 'adaptive'}
            controls = {'persistence': {'a_m': 1., 'a_v': 1., 'b': 0., 'c': 0.}, 'oracle_evaluation_only': worlds.oracle(kv)}
            wr['controls'] = {name: worlds.evaluate(worlds.forecast(model, test), underlying, kv, check, f'rep{i}:{world}:{name}') for name, model in controls.items()}
        reconstructed = {w: {'budgets': {n: {'methods': {name: {'fit': entry['fit']} for name, entry in cell['methods'].items()}, 'cv': cell['cv']}
                                        for n, cell in wr['budgets'].items()}} for w, wr in row['worlds'].items()}
        check(f'rep{i}:all_models_and_selection_frozen', hashlib.sha256(json.dumps(reconstructed, sort_keys=True).encode()).hexdigest() == row['frozen_pretest_sha256'])
        save()
    record['execution_events'] = events
    cells = [cell for row in record['replicates'] for wr in row['worlds'].values() for cell in wr['budgets'].values()]
    counts = {'paired_training_ensembles': sum(len(r['train_initial_moments']) for r in record['replicates']),
              'paired_test_initial_ensembles': sum(len(r['test_initial_observed_moments']) for r in record['replicates']),
              'final_fitted_models': sum(len(c['methods']) for c in cells),
              'CV_candidate_fits': sum(len(candidate['folds']) for c in cells for candidate in c['cv']['candidates'].values()), 'selected_full_budget_refits': len(cells),
              'forecasts': sum(len(v['w2_each_bp']) for row in record['replicates'] for wr in row['worlds'].values()
                               for methods in [*[c['methods'] for c in wr['budgets'].values()], wr['controls']]
                               for entry in methods.values() for v in (entry['metrics'] if 'metrics' in entry else entry).values())}
    record['counts'] = counts
    check('complete:counts', counts == {'paired_training_ensembles': 160, 'paired_test_initial_ensembles': 320, 'final_fitted_models': 120,
                                        'CV_candidate_fits': 960, 'selected_full_budget_refits': 40, 'forecasts': 15360})
    check('complete:twenty_new_seed_keys', len(keys) == 20 and all(k[0] == ROOT for k in keys))
    check('complete:fitting_before_any_test', events == [f'all_selection_and_fitting_rep{i}' for i in range(10)]+[f'test_rep{i}' for i in range(10)])
    check('complete:training_and_test_shapes', all(len(r['train_initial_moments']) == 16 and len(r['test_initial_observed_moments']) == 32 for r in record['replicates']))
    errors = {f'{w}:{n}': {name: [row['worlds'][w]['budgets'][str(n)]['h12_errors_bp'][name] for row in record['replicates']]
                            for name in ('independent', 'structured', 'adaptive')} for w, n in (('matched', 4), ('misspecified', 16))}
    record['primary_gate'] = primary_gate(errors)


def main():
    with RESULT.open('x', encoding='utf-8') as handle:
        record = {'experiment': 'EXP-019', 'issue': 52, 'status': 'started', 'command': COMMAND,
                  'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'source_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, endpoints.__file__, worlds.__file__)},
                  'versions': {'python': platform.python_version(), 'numpy': np.__version__}, 'platform': platform.platform(), 'device': 'CPU',
                  'configuration': {'root_entropy': ROOT, 'replicates': 10, 'rng': 'Generator(PCG64(SeedSequence([20261215,i,split])))',
                                    'budgets_nested': [4, 16], 'lambdas_in_tie_order': [label(s) for s in LAMBDAS],
                                    'folds': 'j contains local ensemble indices i mod 4 = j', 'candidate_loss': '(SSE_mean+SSE_variance)/fold_train_n + lambda*(a_v-a_m^2)^2',
                                    'validation_loss': 'unpenalized one-step normalized squared mean plus variance prediction error; mean over held-out ensembles',
                                    'train_ensembles_paired': 16, 'particles_per_ensemble': 128, 'train_m_uniform_bp': [110, 140], 'train_s_uniform_bp': [12, 18],
                                    'test_laws_mean_sd_bp': endpoints.LAWS, 'test_ensembles_per_law': 8, 'horizons_weeks': endpoints.HORIZONS,
                                    'units_mean_variance': endpoints.UNITS.tolist(), 'grid': 'G=arange(1,1000)/1000; variance G squared', 'c_floor': endpoints.FLOOR, 'variance_ddof': 0,
                                    'world_parameters_simulator_evaluation_only': {'theta_bp': 150., 'equilibrium_variance_bp2': 400., 'kappa_mean_per_week': .5,
                                                                                 'kappa_centered_by_world': worlds.WORLDS},
                                    'draw_order': 'per train ensemble uniform m, uniform s, 128 source normals, 128 innovations; shared across worlds; test law then ensemble, 128 source normals',
                                    'max_active_objective_matrices': 1}, 'checks': {}}

        def save():
            handle.seek(0)
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write('\n'); handle.truncate(); handle.flush()

        save()
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                exercise(record, save)
            record['status'] = 'completed' if all(c['passed'] for c in record['checks'].values()) else 'failed_validation'
        except Exception:
            record['status'] = 'execution_failed'; record['exception'] = traceback.format_exc()
        record['failed_checks'] = [k for k, c in record['checks'].items() if not c['passed']]
        save()
    print(json.dumps({k: record[k] for k in ('status', 'primary_gate', 'failed_checks', 'exception') if k in record}, indent=2))
    return 0 if record['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())

"""EXP-014: freeze/commit first, execute once, retain even partial failures."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from financial_world_model.baselines import ORIGINS, fit_affine_ols, fit_linear_forecasters
from financial_world_model.immediate_jepa import train_immediate_cpu
from financial_world_model.jepa import (
    TRAINING_SEEDS, ChannelScaler, TemporalJEPA, context_features,
    embedding_diagnostics, encode_context,
)
from financial_world_model.reduced_rank import ReducedRank2
from financial_world_model.simulator import generate_histories
from run_baselines import evaluate_split, fit_evaluation_probes
from run_jepa import compact, fit_forecast_readouts, median_range, representation_report, state_rmse, weight_hash
from run_reduced_rank import RRR_TARGETS, load_frozen_jepa, target_features, usefulness

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'docs/exp-014-results.json'
ARTIFACTS = ROOT / 'artifacts/exp-014'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_initial(model, record):
    """Check stored online initialization; reconstruct predictor/EMA by original order.

    EXP-002 did not store initial predictor/EMA arrays: their parity is with the
    unchanged seeded constructor, not an independently archived predictor.
    """
    if weight_hash(model.encoder) != record['initial_encoder_hash']:
        raise ValueError('Initial encoder differs from EXP-002')
    with np.load(ROOT / record['checkpoint'], allow_pickle=False) as archive:
        for name, value in model.encoder.state_dict().items():
            np.testing.assert_array_equal(value.detach().numpy(), archive[f'initial__{name}'])
    # Preserve RNG state: this verification must not affect the training sequence.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(record['seed'])
        expected = TemporalJEPA().float().cpu()
    for actual, reference in zip(model.state_dict().values(), expected.state_dict().values()):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for online, target in zip(model.encoder.parameters(), model.target_encoder.parameters()):
        torch.testing.assert_close(online, target, rtol=0, atol=0)
    return {'initial_encoder_hash': weight_hash(model.encoder),
            'initial_predictor_hash': weight_hash(model.predictor),
            'initial_ema_hash': weight_hash(model.target_encoder),
            'stored_initial_encoder_exact': True, 'seeded_full_constructor_exact': True,
            'predictor_archive_limitation': 'original predictor not archived; unchanged seeded constructor verified'}


def paired_bootstrap(treatment, original):
    """Only prescribed contrast: seed-median relative reduction within each draw."""
    if treatment.shape != (3, 75, 85) or original.shape != treatment.shape:
        raise ValueError('Expected paired errors (3,75,85)')
    if not (np.isfinite(treatment).all() and np.isfinite(original).all()):
        return {'available': False, 'reason': 'nonfinite required contrast'}
    t_sse, o_sse = (np.sum(e**2, axis=2) for e in (treatment, original))
    indices = np.random.Generator(np.random.PCG64(153)).integers(0, 75, (2000, 75))
    t_rmse, o_rmse = (np.sqrt(e[:, indices].sum(axis=2) / (75 * 85)) for e in (t_sse, o_sse))
    if np.any(o_rmse <= 0):
        return {'available': False, 'reason': 'zero reference RMSE'}
    reductions = np.median(1 - t_rmse / o_rmse, axis=0)
    interval = np.quantile(reductions, [.025, .975], method='linear')
    point = np.median(1 - np.sqrt(t_sse.sum(axis=1) / o_sse.sum(axis=1)))
    return {'available': True, 'median_relative_liquidity_rmse_reduction': float(point),
            'percentile_95_interval': interval.tolist(),
            'interval_contains_zero': bool(interval[0] <= 0 <= interval[1]),
            'seed_root': 153, 'replicates': 2000, 'history_count': 75,
            'origins_retained_per_history': 85, 'quantile_method': 'linear',
            'resampling': 'same whole-history indices across methods/seeds; pooled RMSE per seed then median relative reduction',
            'conditional_on': 'fixed train histories, three fixed seeds, simulator; no training-population uncertainty'}


def decisions(test):
    reps, refs = test['representations'], test['references']
    paired, primary = {}, {}
    for seed in TRAINING_SEEDS:
        treatment, original = (reps[f'{family}_{seed}'] for family in ('immediate', 'original'))
        contrasts = {}
        for state in ('fundamental', 'liquidity'):
            t, o = state_rmse(treatment, state), state_rmse(original, state)
            contrasts[state] = {'treatment_to_original_ratio': t / o,
                                'treatment_minus_original': t - o, 'relative_reduction': 1 - t / o}
        for h in ('1', '4', '12'):
            t, o = (r['conditional_spread_response_rmse_bp'][h] for r in (treatment, original))
            contrasts[f'conditional_h{h}_bp'] = {'treatment_to_original_ratio': t / o,
                                                'treatment_minus_original': t - o, 'relative_reduction': 1 - t / o}
        paired[str(seed)] = contrasts
        criteria = {'liquidity_ratio_at_most_0_80': contrasts['liquidity']['treatment_to_original_ratio'] <= .80,
                    'fundamental_ratio_at_most_1_05': contrasts['fundamental']['treatment_to_original_ratio'] <= 1.05,
                    'balanced_accuracy_at_least_0_95': treatment['mechanism_discrimination']['balanced_accuracy'] >= .95,
                    'no_test_collapse': not treatment['embedding_diagnostics']['flagged_near_collapse']}
        primary[str(seed)] = {'criteria': criteria, 'passes': all(criteria.values())}
    descriptive = {family: {str(s): usefulness(reps[f'{family}_{s}'], refs) for s in TRAINING_SEEDS}
                   for family in ('immediate', 'original')}
    counts = {family: sum(v['useful'] for v in records.values()) for family, records in descriptive.items()}
    count = sum(v['passes'] for v in primary.values())
    return {'primary_by_seed': primary, 'primary_passing_seed_count': count, 'primary_target_effect_gate': count >= 2,
            'paired_contrasts': paired, 'paired_contrasts_median_range': median_range(list(paired.values())),
            'descriptive_compact_usefulness': descriptive, 'descriptive_useful_counts': counts,
            'descriptive_compact_usefulness_signal': {k: v >= 2 for k, v in counts.items()},
            'rrr_descriptive_usefulness': {name: usefulness(reps[name], refs) for name in RRR_TARGETS}}


def run():
    if RESULT.exists() or ARTIFACTS.exists():
        raise SystemExit('Refusing EXP-014 rerun/overwrite, including partial failures')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise SystemExit('Commit EXP-014 implementation/protocol before running')
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ARTIFACTS.mkdir()
    result = {'experiment': 'EXP-014', 'status': 'started',
              'frozen_implementation_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
                              'uv': subprocess.check_output(['uv', '--version'], text=True).strip(),
                              'platform': platform.platform(), 'machine': platform.machine(), 'device': 'cpu',
                              'training_dtype': 'float32', 'rrr_dtype': 'float64', 'torch_threads': 1,
                              'interop_threads': 1, 'deterministic_algorithms': True},
              'protocol': {'train_root': 101, 'validation_root': 102, 'test_root': 152,
                           'histories': [350, 75, 75], 'observations_per_history': 100,
                           'origins_inclusive': [3, 87], 'horizons': [1, 4, 12],
                           'target': 'standardized [y(t+1)] repeated 4 times',
                           'seeds': list(TRAINING_SEEDS), 'epochs': 20, 'batch_size': 256,
                           'steps_per_seed': 2340, 'recipe': 'unchanged EXP-002 helpers and exact loop semantics',
                           'primary': '>=2/3 seeds: liquidity ratio<=.80, fundamental ratio<=1.05, BA>=.95, no test collapse',
                           'collapse': 'min SD<.1 or eigenvalue ratio<.01',
                           'bootstrap': 'root153, 2000 paired whole-history draws; median within-draw per-seed relative reductions'},
              'source_sha256': {}, 'training_runs': [], 'checkpoint_verification': {},
              'test_root_status': '152 not generated; all previously inspected research test roots excluded'}
    tracked = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    result['source_sha256'] = {p: sha(ROOT / p) for p in tracked
                               if p.endswith('.py') or p in ('pyproject.toml', 'uv.lock', 'docs/exp-014.md')}
    original_paths = [p for p in tracked if (p.startswith(('src/', 'tests/', 'scripts/', 'artifacts/', 'frontend/'))
                     or p.startswith('docs/exp-') or p == 'docs/research-synthesis.md')
                     and 'immediate_jepa' not in p and 'exp-014' not in p]
    original_hashes = {p: sha(ROOT / p) for p in original_paths}
    result['preserved_original_sha256'] = original_hashes

    def save():
        RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')

    save()
    try:
        train = generate_histories(350, 100, seed=101)
        scaler = ChannelScaler.fit(train.observations)
        result['channel_scaler'] = {'mean': scaler.mean.tolist(), 'scale': scaler.scale.tolist()}
        prior = json.loads((ROOT / 'docs/exp-002-results.json').read_text())
        prior_rrr = json.loads((ROOT / 'docs/exp-003-results.json').read_text())
        encoders, embeddings, rrr_models = {}, {}, {}
        # Verify ALL existing baselines before starting any new optimization.
        for record in prior['training_runs']:
            seed, path = record['seed'], ROOT / record['checkpoint']
            encoder, _, verification = load_frozen_jepa(path, record['final_encoder_hash'], scaler)
            if verification['checkpoint_sha256'] != prior_rrr['checkpoint_verification'][f'jepa_{seed}']['checkpoint_sha256']:
                raise ValueError('Original checkpoint byte hash differs from EXP-003')
            verification['path'] = record['checkpoint']
            encoders[f'original_{seed}'] = encoder
            result['checkpoint_verification'][f'original_{seed}'] = verification
        for record in prior['training_runs']:
            seed = record['seed']
            ledger = {'seed': seed, 'status': 'started', 'epoch_losses': []}
            result['training_runs'].append(ledger)
            save()

            def on_initial(model):
                ledger['initial_verification'] = verify_initial(model, record)
                save()

            def on_epoch(epoch):
                ledger['epoch_losses'].append(epoch)
                save()

            candidate = train_immediate_cpu(train.observations, seed, on_epoch, on_initial)
            if candidate.optimizer_steps != 2340:
                raise ValueError('Incorrect optimizer step budget')
            np.testing.assert_array_equal(candidate.scaler.mean, scaler.mean)
            np.testing.assert_array_equal(candidate.scaler.scale, scaler.scale)
            path = ARTIFACTS / f'seed-{seed}.npz'
            arrays = {f'initial__{k}': v.detach().numpy() for k, v in candidate.random_encoder.state_dict().items()}
            arrays.update({f'final__{k}': v.detach().numpy() for k, v in candidate.encoder.state_dict().items()})
            np.savez_compressed(path, **arrays, channel_mean=scaler.mean, channel_scale=scaler.scale)
            ledger.update({'status': 'complete', 'optimizer_steps': candidate.optimizer_steps,
                           'elapsed_training_seconds': candidate.elapsed_seconds, 'parameter_counts': candidate.parameter_counts,
                           'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': sha(path),
                           'initial_encoder_hash': weight_hash(candidate.random_encoder),
                           'final_encoder_hash': weight_hash(candidate.encoder)})
            encoders[f'immediate_{seed}'] = candidate.encoder
            print(f'Seed {seed}: 20 epochs / 2340 steps saved', flush=True)
            save()
        x = context_features(train.observations, scaler)
        result['rrr_fits'] = {}
        for name, weeks in RRR_TARGETS.items():
            fit_started = perf_counter()
            model = ReducedRank2.fit(x.reshape(-1, 12), target_features(train.observations, scaler, weeks))
            for attr, key in (('x_mean', 'x_mean'), ('y_mean', 'y_mean'), ('encoder', 'encoder'),
                              ('decoder', 'decoder'), ('embedding_scale', 'embedding_train_sd'),
                              ('fitted_output_singular_values', 'fitted_output_singular_values')):
                np.testing.assert_allclose(getattr(model, attr), prior_rrr['rrr_fits'][name][key], rtol=1e-12, atol=1e-12)
            rrr_models[name] = model
            result['rrr_fits'][name] = {'elapsed_fit_seconds': perf_counter() - fit_started,
                                      'parameters_agree_with_exp003': True,
                                      **{k: getattr(model, k).tolist() for k in ('x_mean', 'y_mean', 'encoder', 'decoder', 'embedding_scale')}}
        embeddings.update({name: encode_context(e, train.observations, scaler) for name, e in encoders.items()})
        embeddings.update({name: m.encode(x) for name, m in rrr_models.items()})
        frozen = {name: weight_hash(e) for name, e in encoders.items()}
        forecasts = {name: fit_forecast_readouts(z, train.observations) for name, z in embeddings.items()}
        probes = {name: fit_affine_ols(z.reshape(-1, 2), train.evaluation_only_states[:, ORIGINS].reshape(-1, 2))
                  for name, z in embeddings.items()}
        if frozen != {name: weight_hash(e) for name, e in encoders.items()}:
            raise ValueError('Probe fitting changed encoders')
        result['encoder_hashes_before_probes'] = frozen
        result['encoder_hashes_after_probes'] = {name: weight_hash(e) for name, e in encoders.items()}
        result['train_embedding_diagnostics'] = {name: embedding_diagnostics(z) for name, z in embeddings.items()}
        raw_models = fit_linear_forecasters(train.observations)
        raw_probes = fit_evaluation_probes(train.observations, train.evaluation_only_states)

        def evaluate(histories):
            features = context_features(histories.observations, scaler)
            z = {name: encode_context(e, histories.observations, scaler) for name, e in encoders.items()}
            z.update({name: m.encode(features) for name, m in rrr_models.items()})
            references, _ = evaluate_split(histories, raw_models, raw_probes)
            reports = {name: representation_report(v, histories, forecasts[name], probes[name]) for name, v in z.items()}
            errors = {name: probes[name].predict(v)[..., 1] - histories.evaluation_only_states[:, ORIGINS, 1]
                      for name, v in z.items()}
            return {'references': references, 'representations': reports,
                    'seed_median_range': {family: median_range([reports[f'{family}_{s}'] for s in TRAINING_SEEDS])
                                          for family in ('immediate', 'original')}}, errors

        result['validation'], _ = evaluate(generate_histories(75, 100, seed=102))
        result['all_choices_frozen_before_test'] = True
        save()
        print('Validation saved before test152:', flush=True)
        print(json.dumps({n: compact(r) for n, r in result['validation']['representations'].items()}, indent=2), flush=True)
        result['test_root_status'] = '152 inspected before generation; single common evaluation; never fresh again'
        save()
        result['test'], errors = evaluate(generate_histories(75, 100, seed=152))
        save()  # Retain all scores even if subsequent inference fails.
        result['bootstrap'] = paired_bootstrap(np.stack([errors[f'immediate_{s}'] for s in TRAINING_SEEDS]),
                                               np.stack([errors[f'original_{s}'] for s in TRAINING_SEEDS]))
        result['decisions'] = decisions(result['test'])
        if frozen != {name: weight_hash(e) for name, e in encoders.items()}:
            raise ValueError('Evaluation changed encoders')
        if original_hashes != {p: sha(ROOT / p) for p in original_paths}:
            raise ValueError('Original source/record/checkpoint changed')
        for record in result['training_runs']:
            if sha(ROOT / record['checkpoint']) != record['checkpoint_sha256']:
                raise ValueError('Treatment checkpoint changed')
        result['original_files_preserved_count'] = len(original_paths)
        result['status'] = 'complete; exactly three treatment runs, one test evaluation, one prescribed bootstrap; no tuning'
        result['elapsed_experiment_seconds_excluding_imports'] = perf_counter() - started
        save()
        print(json.dumps({'bootstrap': result['bootstrap'], 'decisions': result['decisions']}, indent=2), flush=True)
    except Exception as error:
        result.update(status='failed; retained without restart', failure=repr(error),
                      elapsed_experiment_seconds_excluding_imports=perf_counter() - started)
        for record in result['training_runs']:
            if record['status'] == 'started':
                record.update(status='failed', failure=repr(error))
        save()
        raise


if __name__ == '__main__':
    run()

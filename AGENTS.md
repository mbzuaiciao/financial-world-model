# Research working agreement

Read this file and the current issue before each task. Preserve existing work.

## Scope and judgment

- Prefer the simplest approach that answers the research question. Stay within the issue's scope.
- Require evidence before adding complexity. Prioritize research over infrastructure.
- Apply rigor proportional to the decision: validate scientific claims carefully; keep setup lightweight.
- Define an explicit stopping rule before work begins and stop when it is met. Record negative and inconclusive results; do not discard them to improve the narrative.

## Scientific practice

- Use independent simulation histories for training, validation, and test sets. Never split overlapping windows from one history across those sets.
- Fit preprocessing on training data only, then freeze it for validation and test.
- Reserve hidden simulator states for evaluation, except in an explicitly labeled oracle baseline. Do not expose them to ordinary predictors or learned representations.
- Record reproducible seeds, configurations, dependency versions, commands, and evaluation conditions.
- Compare learned methods against simple statistical baselines, including a Kalman filter where appropriate, before claiming improvement.
- Disclose uncertainty, assumptions, failure modes, and limitations. Synthetic results do not establish real-market validity or causal effects.

## Research issue record

Each research issue must record: hypothesis, scope, metrics, stopping rule, results (including negative results), and limitations. Distinguish planned work from implemented and validated behavior.

## Current research boundary

Issue #13 (EXP-003) permits exactly two deterministic NumPy rank-two reduced-rank regression fits: primary next-four-observation target and secondary next-week target. Use train 101/350 histories, validation 102/75, fresh test 108/75, 100 observations, origins 3..87, four causal context observations and horizons 1/4/12. Reuse train-only EXP-002 channel scaling, fit separate frozen forecast readouts/supervised evaluation-only state probes, and compare unchanged references/PCA plus all three existing frozen JEPA checkpoints without retraining. Preserve simulator, all previous experiment code/results/checkpoints, lockfiles, educational export and frontend functionality. Freeze code/protocol before generating 108; persist validation before its single evaluation, mark 108 inspected, and bootstrap paired whole histories with root 109 (2000 draws). Never generate/score inspected 103/107 in EXP-003 or tune seeds, thresholds, rank, objectives or models against test. Stop after reporting all outcomes and opening the PR regardless of result. Do not rescue JEPA, add experiments/dependencies/infrastructure/bulk data, retrain neural models, change simulation, build probabilistic models/UI features, or add GPU/cloud, deployment, license, Metis changes or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

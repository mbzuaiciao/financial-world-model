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

Issue #11 (EXP-002) permits exactly the prescribed temporal JEPA candidate on local CPU, three fixed training seeds 201/202/203, matched initial frozen encoders, train-only two-component PCA, and separate frozen affine forecast readouts/supervised evaluation-only state probes. Only training observations from root 101 enter representation training; use validation 102 and fresh test 107 as specified, never inspected root 103 in this experiment. Preserve simulator parameters/draw order, EXP-001 records, educational export, and frontend functionality. PyTorch is the only new direct runtime dependency; commit its lockfile. Freeze all code/protocol/choices before generating root 107; report validation before the single fresh-test evaluation, then mark 107 inspected. No extra seeds/runs, architecture search, test-driven tuning, or threshold changes. Stop on nonfinite training loss and disclose failures; stop after reporting all fixed outcomes and opening the PR whether signals pass or fail. Do not add nonlinear simulation, interventions, probabilistic modeling, portfolio machinery, UI features, generalized experiment infrastructure, GPU/cloud, Metis changes, deployment, license, or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

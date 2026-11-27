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

Issue #9 (EXP-001) permits NumPy persistence/affine OLS forecasts, known-parameter four-observation Kalman filtering, separate supervised evaluation-only state probes, and the fixed protocol/results note. Preserve simulator APIs, canonical parameters, educational export, and lockfiles. Use roots 101/102/103 (350/75/75 histories), four causal observations at origins 3..87, horizons 1/4/12, and paired whole-history bootstrap root 106 (2000 replicates). Fit preprocessing and parameters only on training histories; probes alone may use training hidden labels for evaluation diagnostics, never ordinary forecast inputs. Freeze implementation/protocol before the single test experiment; mark root 103 inspected and retain negative results without retuning seeds, thresholds, or parameters. Stop after recording comparisons and opening the PR. Do not implement JEPA, fitted Kalman/EM, smoothing, nonlinear models, scenario interventions, portfolio machinery, new frontend functionality, or generalized experiment infrastructure. Do not add servers, databases, paid APIs, GPU requirements, deployment, Metis changes, or a license without owner guidance.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

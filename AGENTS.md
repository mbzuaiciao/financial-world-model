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

Issue #17 (EXP-004) permits the frozen four-week EXP-003 RRR encoder, one observation-only affine latent transition and one predictive next-observation readout, plus direct RRR/raw OLS/persistence/known-parameter four-window Kalman references. Use NumPy float64/local CPU, train 101/350, validation 102/75, fresh test 110/75, 100 observations; origins 3..87, transition pairs 3..86, horizons 1/4/12. No encoder/neural refits, hidden labels or simulator parameters in learned fits, stability projection, regularization, new dependencies, simulator/frontend/previous-record/checkpoint changes or tuning. Freeze code/protocol in a commit before running; persist validation before generating 110, mark 110 inspected, evaluate once with overwrite protection. Never generate/score inspected 103/107/108. Bootstrap paired whole histories with PCG64 root 111, 2000 draws. Report all parameters, eigenvalues/timescales, residual temporal dependence, recursive latent errors, forecast/conditional metrics, negative results and limitations. Primary signal: spectral radius <1 and conditional recursive/direct RRR RMSE <=1.25 at both h=4 and h=12. Stop after the single fixed run, required validation, actual-results documentation and focused PR regardless of outcome; no variants, interventions, probabilistic modeling, infrastructure, deployment, Metis or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

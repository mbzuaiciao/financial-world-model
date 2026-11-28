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

Issue #23 (EXP-007) permits exactly three first-20-history samples from roots 112/113/114, 100 observations each. Refit existing EXP-005 fit_budget once per root and verify N20 parameter parity, then freeze all means/encoders/readouts. Fit one centered population covariance of paired [u1,u2,e_spread] residuals at t=3..86 (84N rows) and one uncentered 12-horizon realized spread-error second moment at t=3..87 (85N rows), sharing identical recursive means. Propagate independent weekly joint noise analytically, retain within-week u/e cross covariance, fixed encoded initial covariance zero, h1 variance Cee only. No mean changes, extra covariance fits/shrinkage/tuning, EM/JEPA fits, alternate budgets, dependencies, simulator/prior-record/checkpoint/frontend changes, hidden-label or true-parameter inputs to ordinary fits. Validation 102/75, fresh test 119/75, horizons 1/4/12 and descriptive 12-week cumulative observed-spread sum. Freeze code/protocol in a commit; persist all validation before generating 119, mark inspected and evaluate once with overwrite/failure retention. Never generate/score inspected 103/107/108/110/115/117 in the experiment. Report mean preservation, coverage/width/native Gaussian NLL against same-mean direct residual, raw OLS train-MSE Gaussian and known Kalman, cross-horizon covariance/path scores and residual dependence diagnostics. Only scalar predictive variance floor 1e-6 for scoring, report uses; no covariance projection. Primary >=2/3 roots with propagated coverage in [.85,.95] at all horizons and h12 NLL <= direct same-mean +.01. Bootstrap median paired h12 NLL difference over whole histories, PCG64 root120, 2000 draws, same histories across roots/methods and within-draw median. Retain all negative results/limitations, no conditional/joint calibration or portfolio claims. Stop after these fixed fits, single common test/bootstrap, required Python checks, actual-results/derivation/cost documentation and focused PR regardless of outcome; no rescue fits, new budgets, parameter uncertainty, interventions, portfolio/Metis/deployment or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

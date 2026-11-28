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

Issue #35 authorizes EXP-012 only: one unchanged fit_budget in original World A train136/350x100; fit one uncentered native three-channel one-step residual second moment M over k3..87 and one centered marginal observation covariance D/mean over all training observations. No hidden labels/true parameters in predictor or detector. At t15..87 use12 resolved prediction residuals k=t-12..t-1; marginal comparator uses matching y_(t-11)..y_t timestamps; linear solves only, no flooring/tuning, fail on nonfinite/non-PD matrices. Calibrate pooled linear95th percentiles exclusively on independent A137/75; alert iff score>threshold. Freeze/hash model, matrices and thresholds before fresh A138/B139/C140 tests (75x100 each), unchanged simulators/C400 burn-in. Follow docs/exp-012.md. Primary residual detection gate: A false-alert<=.10 and B/C alert each>=.50, all finite; comparator same criterion descriptive. Separate individual reliability diagnostics: h12 all/alerted/unalerted conditional/realized errors, fixed calibration50/75/90/95 risk-coverage, within-world Spearman; h1/h4 context, world AUROCs, no reliability gate. Only bootstrap root141/2000 independently resampled whole C/A histories retaining73 origins, residual C alert minus A false-alert fraction. Preserve all previous source/simulators/records/checkpoints, synthesis, frontend, dependencies and lockfiles. No old inspected-test generation/scoring, extra seeds/budgets/threshold selection, target-world calibration/adaptation, alternative monitors, covariance tuning/projection/flooring, neural/JEPA/EM training, simulator changes, changepoints, parameter uncertainty, portfolio/Metis/deployment or follow-on issue. Freeze implementation/protocol before research execution; persist model/calibration before fresh tests, mark each inspected before generation, evaluate once and refuse overwrite including partial/failed records. Document derivations, actual/negative results, costs/hashes/versions/limitations; distinguish stationary distributional mismatch detection from individual prediction reliability and changed-law identification. Run uv sync --locked, uv run pytest and diff checks; unchanged frontend needs no build/visual/accessibility checks (disclose). The fixed run is complete: roots138/139/140 are inspected; primary residual detection and comparator criterion failed. Stop after verification and focused PR regardless of outcome; no adaptation or further evaluation.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

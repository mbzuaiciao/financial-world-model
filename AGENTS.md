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

Issue #33 authorizes EXP-011 only: unchanged EXP-009 threshold world/400 burn-in/100 retained observations, exactly three independent training roots131/132/133 with20 histories each; common validation126/75 and fresh test134/75. Independently fit every scaler, rank-two RRR, affine/reference readout, one QuadraticTransition and one centered population residual covariance from its corresponding training observations only. Reuse existing GaussianQuadratic/closure_forecast unchanged, P0=0 and identical predictive readout/h-1 indexing; freeze/hash mean arrays before covariance and verify after scoring. Follow docs/exp-011.md. Primary practical signal>=2/3 valid roots with h12 closure<=.95 affine and h4<=1.05 affine; separate mechanistic signal>=2/3 with h12<=.75 point and h4<=1.05 point. Retain failures without replacement. Only bootstrap: root135/2000 paired whole-history draws shared across all roots/methods, median within draw of h12 closure-versus-affine reductions; unavailable if incomplete. Preserve all prior source/simulators/records/checkpoints, synthesis, frontend, dependencies and lockfiles. No inspected old-test generation/scoring, full-budget fit/root125 reuse, tuning, extra seeds/budgets, alternative models/covariances/projection/flooring, sampling/particles, neural/JEPA/EM training, parameter uncertainty, portfolio/Metis/deployment or follow-on issues. Freeze code/protocol before execution; persist all validation before generating134, mark inspected, evaluate once and refuse overwrite including partial/failed records. Document actual results, negative findings, hashes/versions/costs/limitations. Run uv sync --locked, uv run pytest and diff checks; unchanged frontend needs no build/visual/accessibility checks (disclose). The single EXP-011 evaluation is complete: root134 is inspected, practical signal failed0/3 and separate mechanistic signal passed3/3. Stop after verification and focused PR regardless of outcome.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

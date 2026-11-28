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

Issue #31 authorizes EXP-010 only: reproduce exactly one EXP-009 fit_budget and QuadraticTransition on unchanged threshold-world train125/350, verify parity at rtol/atol1e-12, freeze/hash mean parameters, and estimate one centered population latent residual covariance. Follow docs/exp-010.md for analytical Gaussian first/second-moment propagation through the frozen quadratic transition, fixed initial encoded covariance zero, identical predictive readout and h-1 indexing. Independent validation126/75, fresh test129/75, unchanged400 burn-in and100 retained observations; no generation/scoring of old inspected research tests. Primary mechanistic h12 reduction>=25% versus point recursion/h4<=1.05; separate practical h12 reduction>=5% versus affine/h4<=1.05; retain finite/PSD failures without replacement. One root130/2000-draw paired whole-history bootstrap. Preserve every prior simulator/source/record/checkpoint, frontend, dependencies and lockfiles; no mean changes, tuning, covariance alternatives/projection/flooring, sampling/particles, neural/JEPA/EM training, extra seeds/budgets, parameter uncertainty, portfolio/Metis/deployment or follow-on issues. Freeze code/protocol before execution, persist validation before generating129, mark inspected, evaluate once, refuse overwrite including failed runs. Document derivations, actual results, negative findings, hashes/versions/costs/limitations. Run uv sync --locked, uv run pytest and diff checks; unchanged frontend needs no build/visual checks (disclose). Stop after fixed evaluation, verification and focused PR regardless of outcome.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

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

Issue #29 authorizes EXP-009 only: one separate threshold-transmission world f_next=.95f+.20l+.30(l-1)_++epsilon_f, l_next=.50l+epsilon_l, unchanged Q/H/R/c, 400 process-only burn-in transitions. Preserve all prior source, simulators, records/checkpoints, frontend, dependencies and lockfiles. Follow docs/exp-009.md: independent train125/350, validation126/75, fresh test127/75, 100 retained observations; one existing fit_budget, one quadratic latent transition on the identical encoded pairs with identical frozen encoder/predictive readout, specified references and separate supervised probes. Derive stationary existence, finite burn-in limits and exact stochastic conditional expectations. Fixed primary h12 reduction>=5%, h4 ratio<=1.05 and finite forecasts; separate stress subsets, root128/2000-draw bootstrap. Freeze code/protocol before scientific execution, persist validation before generating127, mark inspected, evaluate once, refuse overwrite and retain all failures. Record actual results, derivations, hashes, versions, costs and limitations. No tuning, alternatives, seeds/budgets, extra nonlinear mechanisms, neural/JEPA/EM training, uncertainty/portfolio/Metis extension, deployment or follow-on issues. Run uv sync --locked, uv run pytest and diff checks; unchanged frontend needs no build/visual checks (disclose). Stop after fixed evaluation, documentation, validation and focused PR regardless of outcome.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

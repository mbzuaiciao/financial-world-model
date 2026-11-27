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

Issues #1, #3, and #5 established the workspace, mathematical specification, Learn page, and verified Python simulator. Issue #7 permits a static-data interactive Explore page and a reproducible educational export using only root 105 (five 100-observation histories) plus the existing two unit-shock paths. Educational hidden states may be explicitly revealed for teaching, default hidden; they are separate from research data and remain unavailable to ordinary learners. Keep simulator APIs, parameters, draw order, and lockfiles unchanged. Permit only the specified scenario scaling and illustrative fixed-CS01 calculation, not a portfolio engine. Stop once export agreement/reproducibility, tests/build, and feasible browser checks are reported and the PR is opened. Do not implement baselines, Kalman filtering, JEPA, probabilistic modeling, or experiment infrastructure. Do not add servers, databases, paid APIs, GPU requirements, deployment, Metis changes, or a license without owner guidance.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

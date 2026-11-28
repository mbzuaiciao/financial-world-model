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

Issue #42 explicitly authorizes only EXP-014, a separate bounded target-construction contrast addressing deferred Issue #37. Phase I/II and their synthesis remain concluded and byte-for-byte preserved. Read Issue #42, Issue #37, EXP-002/003 and original implementation first. Freeze protocol/code before execution. Exactly three immediate-target JEPA runs (201/202/203), original World A train101/350, descriptive validation102/75, fresh test152/75, one paired whole-history bootstrap153/2000; no prior inspected test scoring, original JEPA retraining, alternative target, architecture, tuning, extra seeds, dependencies or follow-on issue. Preserve original recipe/source/records/checkpoints, simulator, dependencies/lockfiles and frontend. Only minimal new trainer/runner/tests, EXP-014 documentation/results/artifacts and narrow README/milestone/current-boundary status changes are authorized. Issue #42 verification supersedes generic initialization below: `uv sync --locked`, `uv run pytest`, preservation/link/focused diff checks and `git diff --check`; unchanged frontend requires no npm/build/visual/accessibility checks, disclose omissions. All previously inspected roots remain inspected. Retain negative/inconclusive outcomes and distinguish temporal-target evidence from proof of persistence bias. Stop after the prescribed comparison, documented outcomes, one focused PR and reported commit SHA regardless of result. Issue #37 remains independent; no additional research authorization follows.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

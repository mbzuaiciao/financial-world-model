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

Issue #42 authorized only EXP-014, the separate bounded immediate-target JEPA contrast addressing independent Issue #37. The experiment is complete: exactly three treatment seeds 201/202/203, original World A train 101/350 and descriptive validation 102/75, one test 152/75 evaluation and one bootstrap 153/2000. Primary gate failed (1/3); preserve negative findings alongside the positive descriptive median improvement. Root 152 and all previously recorded test roots remain inspected. No further experimental authorization is active. Preserve all previous source/tests/simulators, records/checkpoints, Phase I/II synthesis, dependencies/lockfiles and frontend byte-for-byte. No rerun, additional target, architecture, fitting, seed, tuning, dependency, deployment or follow-on issue. Remaining closure work is only documentation/static verification and one focused PR with reported commit SHA, then stop regardless of outcome. Issue #42 verification supersedes generic initialization below: `uv sync --locked`, `uv run pytest`, preservation/link/focused diff checks and `git diff --check`; the first two passed for the frozen implementation. Unchanged frontend requires no npm/build/desktop/mobile/visual/accessibility checks; disclose omissions. Findings in docs/exp-014.md and JSON are evidence about this target construction, not proof of persistence bias or settlement of Issue #37. Future research requires separate explicit authorization.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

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

Issue #40 authorizes documentation-only Phase II closure. Phase I (EXP-001–007) and Phase II (EXP-008–013) are concluded; no experimental authorization is active. Append a clearly labeled Phase II synthesis to docs/research-synthesis.md, preserving all prior Phase I text and historical decisions/verification. Cross-check every summarized numerical result, gate, split, methodological claim and local link against the original EXP-008–013 Markdown/JSON and source notes. Preserve all original experiment records, source/tests/simulators, artifacts/checkpoints, dependencies/lockfiles and frontend byte-for-byte. Only narrow README/milestone status and this current boundary may also change. Retain positive/negative/inconclusive findings; distinguish exact mathematical deductions, empirical evidence, hypotheses and proposed explanations. No simulation, scientific evaluation, fitting, new architecture, dependency installation, test suite, frontend build, visual/accessibility checks, tuning, adaptation, deployment or additional research issue. The issue's static-only verification supersedes the generic initialization checks below for this task: verify preservation and links, review the focused diff and run git diff --check; disclose omissions and actual audit scope/counts/inconsistencies/limitations. All previously recorded test roots, including 123/127/129/134/138/139/140/148/149/150, remain inspected. Issue #37 is deferred and independent; closure permits only noting an opportunity for separately authorized review, with no obligation to pursue or rescue JEPA and no new objective/threshold/seed/experimental number/protocol here. Stop after verified documentation, one focused PR and reported commit SHA. Future research requires separate explicit authorization.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

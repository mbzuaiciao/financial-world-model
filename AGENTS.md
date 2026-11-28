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

Issue #25 authorizes documentation-only Phase I closure: update the consolidated synthesis for EXP-001–007, its prominent README link/description and narrow roadmap/milestone status, and only this current research boundary. Verify numerical claims, thresholds, roots/budgets, units and links against committed Markdown/JSON; retain positive, negative and inconclusive findings, distinguish deductions/evidence/hypotheses/open questions, and preserve all original records/source/checkpoints/simulator/dependencies/lockfiles/frontend. Conclude Phase I; outline richer controlled economic interactions (preferred candidate), structural uncertainty/reliability and a separate bounded JEPA investigation as possible Phase II directions without parameters, protocol or implementation. No simulator calls, experiment/model runs, new dependencies, tests/build required, deployment, portfolio/Metis work or follow-on issues. Record verification, discrepancies/editorial choices and checks not performed. Stop after verification and focused PR regardless of narrative; no EXP-008 or Phase II work.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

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

Issue #38 authorizes EXP-013 only. Follow docs/exp-013.md: exactly one unchanged fit_budget per existing A/B/C world on roots142/143/144, 350x100 each; C additionally existing quadratic transition/centered latent residual covariance and Gaussian moment closure. One centered native three-channel training one-step residual covariance per candidate k3..87; zero-mean Gaussian scoring, strict finite/PD, no floors/tuning. At origins15..87 use exactly12 causal resolved one-step likelihoods k=t-12..t-1; equal prior, stable normalized exponentiated SUM log scores. Same weights at h1/4/12, h-1 transitions/P0=0; compare weighted/equal/A/B/C and explicitly label-assisted candidate selection. No evaluation labels/hidden states/true parameters enter weights or ordinary predictions; exact world truth scoring only. Freeze implementation/protocol before execution, persist/hash/freeze all fits before independent A145/B146/C147 validation; persist all validation before fresh A148/B149/C150 tests, 75x100 each. Mark inspected before generation, evaluate once, refuse overwrite including partial/failed records. Primary gate weighted h12<=.95 A-only AND<=.95 equal in BOTH B/C, <=1.05 A-only in A, finite valid everywhere. Report all criteria/failures, native realized and conditional errors, weight/entropy/accuracy and within-world Spearman descriptively, no posterior calibration claim. Only bootstrap root 151/2000 independent whole histories within B/C, paired methods retaining73 origins, equal-world mean relative RMSE reduction weighted versus equal. Preserve all previous source/simulators/records/checkpoints, synthesis, frontend, dependencies and lockfiles. No old inspected-test generation/scoring, extra seeds/budgets/candidates/scores/temperatures, adaptation/calibration/selection, new architecture/mechanism/dependencies, covariance tuning/floor/projection, neural/JEPA/EM, simulator changes, changepoints, parameter uncertainty, portfolios/deployment or follow-on issue. Issue #37 is deferred and independent. Record actual/negative outcomes, hashes/versions/costs/limitations. Run uv sync --locked, uv run pytest and diff checks; unchanged frontend needs no build/visual/accessibility checks (disclose). The fixed run is complete: roots 148/149/150 are inspected. Primary practical gate failed (A preservation and B comparison to equal averaging); the positive descriptive bootstrap does not rescue it. Stop after verification and focused PR regardless of outcome; no further fitting, adaptation or evaluation.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

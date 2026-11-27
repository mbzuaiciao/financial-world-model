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

Issue #19 (EXP-005) permits exactly 12 subset-only NumPy float64/local CPU configurations: independent train roots 112/113/114, each 350 histories with nested first-N budgets 5/20/50/350, 100 observations/history. Relearn each budget's channel scaler, rank-two four-week RRR, train-SD embedding, affine transition/predictive readout, direct RRR h4/h12 and raw OLS h1/h4/h12; share the h1 RRR readout. Fit separate subset-only supervised evaluation probes (RRR/raw), never label inputs to ordinary models. Origins 3..87, transition pairs 3..86, horizons 1/4/12. Common validation 102/75 and fresh test 115/75; fit all configurations and persist all validation before generating 115, mark inspected, evaluate once with overwrite protection. Do not reuse root101/full-budget parameters, generate/score inspected test roots 103/107/108/110 in the experiment, tune, regularize, stabilize, change rank/objectives/seeds, train neural models, change simulator/earlier records/checkpoints/dependencies/lockfiles/frontend or add infrastructure. Primary N20 signal: at least 2/3 roots stable, both state errors and every recursive conditional error <=1.25 same-root N350, two positive stable eigenvalues within .10/.03 of .50/.95. Separately report N20 median paired h12 conditional reduction >=5% versus raw OLS and root116 paired whole-history 2000-draw interval with within-draw root median. Retain failed/nonfinite fits, all learning curves, negative outcomes and limitations. Freeze code/protocol in a commit before running. Stop after exactly these configurations, single common fresh-test evaluation, required Python validation, results documentation and focused PR regardless of outcome; no variants, extra budgets/seeds, probabilistic models, frontend features, deployment, Metis or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

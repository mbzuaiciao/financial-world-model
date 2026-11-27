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

Issue #21 (EXP-006) authorizes exactly three observation-only NumPy float64/local CPU linear Gaussian EM fits: first20 histories of roots112/113/114, 100 observations each, train-only channel scaling. One signed observation-PCA initializer; zero-intercept F, fitted D,c,Q,R,m0,P0; full covariances, symmetrized/eigenvalue floor1e-6 at initialization/each M-step, no stability projection. Exactly30 updates, no restarts/selection/tuning; retain initial/final parameters, likelihood trace/decreases, floor counts and numerical failures. Kalman filtering and RTS smoothing/next-times-previous lag moments only for training EM; evaluate causal four-observation windows reset to learned m0/P0, origins3..87, horizons1/4/12, no smoothing/future inputs. Refit exactly three same-budget EXP-005 reference sets with parameter parity checks; separate causal filtered-state/RRR/raw supervised probes are evaluation only. Validation102/75, fresh test117/75; freeze code/protocol in a commit, persist all validation before117, mark inspected, evaluate one common dataset with overwrite protection. Never generate/score inspected103/107/108/110/115 in the experiment. Primary: >=2/3 roots finite/stable with conditional h1 RMSE<=.95 same-root recursive RRR and h4/h12<=1.25. Report marginal90% spread coverage/width/native NLL with measurement noise, known Kalman and train-residual raw-OLS Gaussian references; separate coverage signal [.85,.95] at every horizon. Bootstrap paired whole histories root118,2000 draws, median paired h1 reduction within draw; unavailable if any fit fails. Preserve all prior source/records/checkpoints, simulator, dependencies/lockfiles/frontend. Stop after these fits, single test, all outcomes/derivations/limitations, required Python checks and focused PR regardless of result; no alternate fits/budgets, neural training, probabilistic extensions, infrastructure, portfolio/Metis/deployment/frontend changes or follow-on issues.

Validate initialization with `uv sync`, `uv run pytest`, and, from `frontend/`, `npm ci` and `npm run build`. Inspect desktop and mobile layouts if tooling permits; report any visual or accessibility checks that were not performed.

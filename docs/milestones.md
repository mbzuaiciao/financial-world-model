# Proposed research milestones

The synthetic simulator and its implementation verification are complete in Issue #5; learning milestones remain proposals. Issue #3 added the mathematical specification and static educational lesson. Turn each milestone into a bounded research issue before implementation. Predeclare exact configurations, split seeds, metrics, evaluation methods (including alignment/probes), and decision thresholds in that issue; the qualitative stopping rules here do not substitute for those choices. Record results and limitations even when the hypothesis fails.

## 0. Workspace initialization — Issue #1

- Hypothesis: a small Python workspace and static research page are enough to begin reproducible research without modeling infrastructure.
- Scope: instructions, documentation, importable package, smoke test, and Astro landing page.
- Metrics: `uv sync`, `uv run pytest`, `npm ci`, and `npm run build` exit successfully; desktop/mobile inspection if available.
- Stopping rule: these checks pass, limitations are reported, and the change is submitted for review. No modeling implementation.
- Results: record actual validation outcomes in the pull request.
- Limitations: setup checks provide no evidence about financial modeling quality.

## Mathematical foundations and Learn — Issue #3

- Hypothesis: distinct hidden mechanisms can produce identical immediate spread widening but different subsequent dynamics.
- Scope: [canonical mathematical specification](mathematical-foundations.md), static Learn page, independent arithmetic checks, and narrow documentation updates. No modeling implementation.
- Metrics: verified equations, numerical examples, half-lives, and matrix ranks; passing required test/build checks and frontend inspection where available.
- Stopping rule: complete and validate the note and lesson, submit for review, then stop.
- Results: analytical examples establish the hypothesis within the specified model; software validation outcomes are recorded in the PR. No empirical results.
- Limitations: illustrative provisional parameters, Gaussian levels that can become negative, no real-market validity or causal claim.

## 1. Synthetic credit market — Issue #5

- Hypothesis: the simulator reproduces the stipulated stationary linear Gaussian dynamics and distinct conditional responses to equal fundamental and liquidity shocks.
- Scope: fixed-parameter NumPy generator, separate observable/evaluation-only arrays, independent spawned streams, and zero-noise scenarios; see [usage and predeclared verification](simulator.md).
- Metrics: deterministic/reproducibility tests and the fixed diagnostic thresholds in Issue #5, using only root 104 (2,000 histories × 100 observations). Future split roots 101/102/103 receive structural/reproducibility checks only.
- Stopping rule: report every check, investigate implementation errors without changing seeds, parameters, or thresholds, and open the PR. No follow-on implementation.
- Results: 21 tests passed; all 18 diagnostic checks passed on the first run. Negative observed spreads: 0.924%, with no positivity gate. Full measured values and environment are in the [verification record](simulator-verification.json).
- Limitations: implementation sanity checks are not formal inference; stipulated, uncalibrated mechanisms cannot establish real-market behavior or causality. No learning or portfolio risk machinery.

## Educational Explore page — Issue #7

- Hypothesis: visualizing identical initial spread widening with different persistence, and comparing observable histories with explicitly revealed hidden states, illustrates why understanding risk requires more than one observation. This is pedagogical, not a user-study claim.
- Scope: an interactive Astro page consuming a reproducible educational-only Python export, scenario scaling, and a fixed-CS01 illustration. No simulator, API, parameter, lockfile, or research-data changes.
- Metrics: exact export regeneration/agreement; root 105 only, five 100-observation histories and two 13-point scenarios; magnitude 0/1/2 and week 0/1/4/12 numerical checks; required tests/build and feasible browser interaction/accessibility checks.
- Stopping rule: complete and validate the page, report actual results and limitations, open the PR, then stop. No learning implementation.
- Results: recorded in [Explore verification notes](explore.md) and the PR.
- Limitations: synthetic, uncalibrated educational illustrations; no empirical learning, portfolio-risk, causal, or formal usability validation. Hidden values are bundled for teaching, not secure behind the reveal control.

## 2. Statistical baselines

- Hypothesis: simple predictors explain enough dynamics to provide a meaningful bar for representation learning.
- Scope: persistence and linear baselines plus a Kalman filter with explicit state/observation assumptions. Any hidden-state oracle must be labeled and reported separately.
- Metrics: held-out observation forecast error by horizon and stress regime; compare with oracle results only as a diagnostic.
- Stopping rule: freeze training-only preprocessing, tune on validation histories, and report the fixed baseline comparison on untouched test histories.
- Results: pending.
- Limitations: baseline quality depends on assumptions, observability, and tuning budget.

## 3. Minimal JEPA

- Hypothesis: predictive representation learning improves held-out observation forecasts over the frozen simple baselines.
- Scope: one minimal JEPA candidate with an observable-input prediction probe; no architecture search or infrastructure expansion.
- Metrics: the same forecast errors as baselines, variation across predeclared seeds, and representation-collapse diagnostics.
- Stopping rule: complete a bounded comparison and retain negative results; stop or revise the hypothesis if gains are absent or unstable.
- Results: pending.
- Limitations: lower representation loss alone is not evidence of useful prediction, risk estimation, or market understanding.

## 4. Evaluation and failure analysis

- Hypothesis: any observed benefit persists across held-out histories and predeclared stress scenarios.
- Scope: robustness and failure analysis; hidden states may diagnose stress discrimination during evaluation only. Do not use test findings for further tuning without a new held-out test set.
- Metrics: evaluation-only hidden-state recovery, stress discrimination, and conditional response fidelity as evidence about state/mechanism understanding; forecast error by horizon/regime is complementary. Report variability across seeds/scenarios. Neither forecast superiority nor low latent loss alone establishes understanding.
- Stopping rule: report the predeclared comparisons, uncertainty, and failure cases, including inconclusive outcomes.
- Results: pending.
- Limitations: synthetic distribution shifts are finite and designed; robustness here does not demonstrate real-market transfer.

## 5. Uncertainty and scenario reasoning — contingent

- Hypothesis: only after predictive value is established, model outputs may support useful uncertainty/scenario reasoning about synthetic portfolio risk.
- Scope: propose a bounded follow-up; consider Metis integration only after evidence warrants it. No Metis modifications are authorized now.
- Metrics: propose calibration, interval coverage/sharpness, and scenario sensitivity against simple references before implementation.
- Stopping rule: proceed only with an explicit hypothesis, evaluation design, and bounded decision threshold; otherwise retain this as a proposal.
- Results: pending.
- Limitations: synthetic calibration does not imply valid investment decisions or causal counterfactuals.

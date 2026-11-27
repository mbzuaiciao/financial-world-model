# Proposed research milestones

These are proposals, not implemented capabilities or measured results. Turn each milestone into a bounded research issue before implementation. Predeclare exact configurations, seeds, metrics, and a decision threshold in that issue; the qualitative stopping rules here do not substitute for those choices. Record results and limitations even when the hypothesis fails.

## 0. Workspace initialization — Issue #1

- Hypothesis: a small Python workspace and static research page are enough to begin reproducible research without modeling infrastructure.
- Scope: instructions, documentation, importable package, smoke test, and Astro landing page.
- Metrics: `uv sync`, `uv run pytest`, `npm ci`, and `npm run build` exit successfully; desktop/mobile inspection if available.
- Stopping rule: these checks pass, limitations are reported, and the change is submitted for review. No modeling implementation.
- Results: record actual validation outcomes in the pull request.
- Limitations: setup checks provide no evidence about financial modeling quality.

## 1. Synthetic credit market

- Hypothesis: a controlled observation process can express persistent fundamental stress and transient liquidity stress with distinguishable temporal behavior.
- Scope: the smallest simulator needed to test this hypothesis; document assumptions and observables separately from hidden states.
- Metrics: reproducibility under fixed seeds, stress persistence/decay summaries, and observation sanity checks.
- Stopping rule: predeclared checks pass for independent train/validation/test histories, or report why the construction is unsuitable. Do not expand realism without evidence.
- Results: pending.
- Limitations: chosen mechanisms cannot establish how real credit markets behave.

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
- Metrics: forecast error by horizon/regime, evaluation-only stress discrimination, and variability across seeds and scenarios.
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

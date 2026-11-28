# Proposed research milestones

**Phase I and Phase II are concluded.** The [research synthesis](research-synthesis.md) preserves the original Phase I account and appends [Phase II findings — EXP-008–013](research-synthesis.md#phase-ii-research-synthesis--exp-008-through-exp-013). The bounded experiment sections and earlier proposal/verification language below remain historical records. Issue #40 closed Phase II through documentation only. Issue #42 separately authorized [EXP-014](exp-014.md), now completed with a failed primary gate (1/3 seeds); the historical synthesis remains unchanged. The project and unresolved scientific questions remain open, including independent Issue #37. Any future research requires explicit authorization and its own question, evidence, evaluation design and stopping rule.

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

## 2. Statistical baselines — EXP-001 / Issue #9

- Hypothesis: correctly specified filtering supports useful state/conditional-dynamics inference; observable-only affine OLS offers a fairer reference for future learned representations.
- Scope: persistence, per-horizon affine OLS, and a known-parameter Kalman filter; separate supervised evaluation-only state probes. No JEPA or fitted Kalman/EM.
- Metrics: state RMSE/R², relative-state balanced accuracy on abs(f−l)>=0.5, conditional spread-response RMSE, and per-channel/per-regime forecast MAE/RMSE. [Exact protocol and equations](exp-001.md) fix windows, splits, thresholds, and whole-history bootstrap before test evaluation.
- Stopping rule: retain all outcomes under the predeclared >=5% primary improvement and Kalman state/accuracy thresholds; report, mark test root 103 inspected, open the PR, then stop without retuning.
- Results: 40 tests passed; the single frozen run completed without failures or retuning. Test 12-week spread RMSE: persistence 50.2379 bp, OLS 38.5314 bp; relative improvement 23.30%, paired 95% interval [22.09%,24.51%]. Kalman state RMSEs 0.1901/0.1955, balanced accuracy 0.9867. Both provisional signals passed; incomplete recovery and small finite-sample reversals are retained in the note/record. Root 103 is inspected.
- Limitations: known-parameter Kalman is information-advantaged; state probes are supervised diagnostics. Synthetic bootstrap uncertainty is descriptive, not real-market inference. Later comparisons on root 103 reuse an inspected benchmark and require a new confirmatory root in a later issue if warranted.

## 3. Compact temporal JEPA — EXP-002 / Issue #11

- Hypothesis: a supplied two-dimensional bottleneck trained from temporal observations retains useful state/conditional-dynamics information near raw-window linear references; random/PCA controls test whether learning adds value.
- Scope: exactly one fixed CPU architecture and three seeds 201/202/203, matched initial frozen encoders, two-component PCA, and frozen affine forecast/state evaluation readouts. Hidden states never enter representation training.
- Metrics: separate state RMSE/R², relative-state discrimination, conditional response fidelity, per-channel/regime forecasting, collapse diagnostics, losses and runtime; each seed plus median/range. [Fixed protocol and first-principles note](exp-002.md) declares all thresholds before fresh root 107.
- Stopping rule: retain exactly the three fixed runs and controls, validate once on 107 after freeze/validation reporting, record every outcome and stop after PR submission whether compact usefulness or learning-benefit criteria pass or fail. No extra runs/tuning.
- Results: locked sync/51 tests passed; exactly three 20-epoch CPU runs completed and root 107 was evaluated once after validation. Compact usefulness failed (0/3) due to liquidity-state error (1.61–1.78× raw probe). The separate descriptive random/PCA benefit thresholds passed; median trained conditional RMSE 3.2486 bp vs PCA 5.9814 and random median 12.9868. No collapse flags or failed/nonfinite runs; approximately 4.289 s training / 5.321 s experiment wall time excluding imports. Full losses, metrics, negative findings and costs are retained; root 107 is inspected.
- Limitations: dimension two is supplied, readout/state supervision is evaluation-only, regularizers do not guarantee noncollapse, three-seed variation is not sampling uncertainty, and simple references may suffice. No real-market, causal or portfolio-risk claim.

## EXP-003 predictive compression control — Issue #13

- Hypothesis: the liquidity deficit of EXP-002 is not necessary for a rank-two four-week predictive representation in this stipulated world.
- Scope: exactly two closed-form NumPy RRR fits, fixed one/four-week targets, frozen existing JEPA checkpoints without retraining, refitted raw/PCA references and evaluation-only probes. [Derivation and fixed protocol](exp-003.md).
- Metrics: separate state/discrimination/conditional-dynamics/forecast scores, original usefulness thresholds, primary four-week liquidity reduction ≥20% versus median frozen JEPA, paired whole-history 95% interval (2000 draws, root 109); secondary horizon contrast is descriptive.
- Stopping rule: commit protocol first, report validation 102, evaluate fresh 108 once, retain all outcomes and stop after PR submission regardless of result.
- Results: locked sync/59 tests passed; exactly two RRR fits and the single fresh-test evaluation completed without failures. Primary signal passed: four-week liquidity RMSE 0.200396 vs median frozen JEPA 0.330160, reduction 39.30%, paired 95% interval [37.58%,41.48%]. Both RRRs passed usefulness; one-week did not improve liquidity and raw state probes remained slightly better. Frozen JEPA retained its liquidity deficit (3/3). About 0.025 s RRR fitting / 1.012 s experiment excluding imports, zero neural training. Root 108 inspected; 103/107 excluded.
- Limitations: success would establish predictive compression feasibility here, not isolate a JEPA loss/architecture/optimization effect or establish real-market validity; failure would not prove an inherent tradeoff.

## EXP-004 affine latent dynamics — Issue #17

- Hypothesis: frozen four-week RRR coordinates support one learned affine transition and predictive readout with recursive mean forecasts near direct readouts.
- Scope: observation-only NumPy affine fits, unchanged RRR encoder, direct RRR/raw OLS/persistence/known Kalman references; [protocol, mathematics and actual results](exp-004.md).
- Metrics: native-channel/regime forecast errors, conditional spread-response ratios, eigenvalues/half-lives, latent-window errors and residual temporal dependence; root-111 paired whole-history interval.
- Stopping rule: code/protocol commit, train 101, persist validation 102, evaluate fresh 110 once, report all outcomes and open focused PR regardless of result; no tuning or refits.
- Results: provisional feasibility passed, spectral radius 0.949544 and conditional recursive/direct ratios 0.998976/0.995602 at h=4/12. Twelve-week relative excess −0.4398%, paired 95% interval [−0.6319%,−0.2360%]. Root 110 inspected. Realized forecasts do not uniformly improve; small nonzero residual correlations and growing latent rollout errors remain.
- Limitations: no economic-axis identification, Markov proof, noise/generative model, causal interpretation, uncertainty calibration or real-market validity. All earlier records remain unchanged.

## EXP-005 sample efficiency — Issue #19

- Hypothesis: subset-trained RRR and affine dynamics retain full-data state/conditional accuracy at N=20; a separate hypothesis compares sample efficiency against raw OLS.
- Scope: exactly roots 112/113/114 × nested 5/20/50/350 histories, independent subset-only preprocessing/fits/probes, single common test 115; [protocol and actual learning curves](exp-005.md).
- Metrics: state recovery/discrimination, spectrum/timescales, conditional and realized forecast errors, N20 retention relative to same-root N350, paired conditional comparison versus raw OLS and root116 test-history bootstrap.
- Stopping rule: commit code/protocol, persist all validation before fresh test, retain all 12 outcomes and stop after required validation/documentation and focused PR, regardless of result.
- Results: all fits completed; N20 retention failed (0/3). Separate N20 median h12 conditional reduction versus raw OLS was 18.97%, paired 95% interval [15.67%,22.17%], but one root slightly favored raw OLS. N50 passed 2/3 descriptive retention gates; stable near-stipulated spectra did not ensure N20 accuracy. Root115 inspected; nonmonotonic outcomes retained.
- Limitations: favorable stationary synthetic distribution; three roots and dependent nested budgets are not real-market data requirements, training-population intervals, causal isolation or general superiority. No probabilistic calibration/Markov/economic-axis claims.

## EXP-006 linear Gaussian estimation — Issue #21

- Hypothesis: joint observation-only estimation improves N20 conditional predictions versus sequential RRR and yields useful marginal uncertainty.
- Scope: roots 112/113/114 first 20 histories, one PCA initializer, exactly 30 EM updates per root, full covariance floor 1e-6; training-only RTS smoothing, causal four-window test 117; [derivations and actual outcomes](exp-006.md).
- Metrics: conditional/realized forecast errors, separate diagnostic state recovery, spectrum/half-lives, native marginal 90% spread coverage/width/NLL, paired root 118 h1 conditional bootstrap.
- Stopping rule: commit code/protocol, persist validation before 117, retain all three fits/failures and stop after fixed test/bootstrap, required validation, actual documentation and focused PR; no restarts/tuning/extra iterations.
- Results: all 30-update fits completed, reference parity exact. Primary mean signal failed 0/3; median h1 conditional reduction versus recursive RRR −19.90%, paired 95% interval [−22.54%,−17.43%]. Separate marginal coverage passed 3/3; learned NLL was worse than raw-OLS Gaussian and known Kalman, slow persistence underestimated, and likelihood gains tiny. Root 117 inspected.
- Limitations: likelihood/stability/marginal coverage do not establish correct state semantics, conditional calibration or real-market validity. Fixed initialization/floors/update budget and learned-prior window reset remain constraints; no cause of failure isolated.

## EXP-007 stochastic residuals — Issue #23

- Hypothesis: a shared joint latent-innovation/spread-residual covariance adds useful uncertainty around unchanged recursive RRR means.
- Scope: exactly roots 112/113/114 first 20 histories, unchanged EXP-005 mean fits with exact parameter parity, one paired 3x3 covariance and direct same-mean 12x12 second moment per root; [derivations and actual outcomes](exp-007.md).
- Metrics: unchanged conditional/realized spread errors, marginal 90% coverage/width/native NLL, cross-horizon covariance and cumulative 12-week spread-sum diagnostics, residual dependence; paired root 120 h12 NLL bootstrap.
- Stopping rule: code/protocol commit, persist validation before 119, single common fresh test and prescribed bootstrap, all outcomes/limitations, required validation and focused PR regardless of signal; no mean changes or covariance tuning.
- Results: provisional feasibility passed 3/3; no mean changes or fit failures. H12 propagated NLL was slightly worse than same-mean direct covariance for every root; median excess +0.000314 nats, paired 95% interval [+0.000208,+0.000395]. Path covariance discrepancies were mixed and residual dependence remained. Root 119 inspected.
- Limitations: an approximate encoded-process noise law, not an economic state-space identification; marginal feasibility does not establish superior covariance, conditional/joint calibration, real-market validity or portfolio scenarios.

## Phase I closure — Issue #25

Documentation-only synthesis verified against all seven committed Markdown/JSON records. Recursive RRR means with direct residual second moments are the best-supported minimal research reference in this world; propagated covariance is a feasible alternative, not demonstrated superiority or a deployment selection. Primary failures in EXP-002/005/006 and the unfavorable direct-baseline comparisons in EXP-007 remain visible.

Possible Phase II directions are richer synthetic economic interactions (preferred candidate, one controlled interaction), structural uncertainty/model reliability, and a separate bounded JEPA investigation. A fixed linear coupling remains linear Gaussian; actual nonlinear or regime-dependent dynamics need a separately specified stable generator. No parameters, experiment protocol, implementation or follow-on issue are chosen. Semantic identification, richer dynamics, structural/parameter uncertainty, conditional/joint calibration, interventions and real-market evidence remain unresolved.

## EXP-008 liquidity-to-fundamental transmission — Issue #27

- Hypothesis: retrained observation-only rank-two RRR and affine dynamics remain useful with one directed interaction; separate label-assisted alignment approximates its transmission.
- Scope: one separate stationary coupled world, train121/350, validation122/75, fresh test123/75, existing full-budget method and prescribed references/probes. [Derivations, fixed protocol and actual results](exp-008.md).
- Metrics: conditional/realized native forecasts, state RMSE/R²/discrimination, guarded supervised alignment, spectrum/residual dependence and one root124 paired whole-history contrast.
- Stopping rule: freeze code/protocol, save validation before fresh test, evaluate once, retain all outcomes, validate/document and open the focused PR regardless of outcome; no tuning or further work.
- Results: forecast feasibility passed, recursive/correct-Kalman conditional ratios 1.023530/1.015135/1.113179 at h1/4/12. Separate alignment passed, off-diagonals .195914/−.000465. H12 conditional reduction versus misspecified Phase I Kalman 71.9113%, paired 95% interval [70.9997%,72.7712%]. Raw state probes and correct coupled Kalman remained better; recursive realized h12 forecast slightly trailed direct RRR/raw OLS. Root 123 inspected; no retuning.
- Limitations: retraining rather than zero-shot transfer, changed stationary distribution, supplied rank/informative proxies, label-assisted alignment, residual dependence; no causal, nonlinear, structural-uncertainty, scenario or real-market validity claim. Phase I remains intact.

## EXP-009 threshold transmission and quadratic dynamics — Issue #29

- Hypothesis: one minimal quadratic transition improves long-horizon conditional forecasts over the same-encoder/readout affine model in a threshold-transmission world.
- Scope: separate nonlinear simulator, fixed 400-transition burn-in, train125/350, validation126/75, fresh test127/75; one RRR/affine fit, one quadratic latent transition and prescribed references/probes. [Derivations, frozen protocol and actual results](exp-009.md).
- Metrics: exact stochastic conditional targets, native realized errors, severe-liquidity/complementary subsets, state diagnostics, rollout finiteness/magnitudes and one root128 paired whole-history bootstrap.
- Stopping rule: freeze before execution, persist validation before fresh test, evaluate once, retain failures, validate/document and open focused PR regardless of outcome. No tuning or alternatives.
- Results: primary gate failed. Quadratic/affine conditional ratios h1/4/12 were 1.000000/.901475/2.618608, all forecasts finite. H12 relative reduction −161.8608%, paired 95% interval [−169.0219%,−154.5241%]. Stress h4 improved but h12 worsened in both subsets; direct quadratic raw OLS beat quadratic recursion at h12 but trailed affine. Root 127 inspected; no retuning.
- Limitations: approximate finite burn-in, supplied rank/informative proxies, fixed linear readout, polynomial misspecification/plug-in recursion and one training realization; cannot isolate failure cause, infer neural necessity, global polynomial stability, causal validity or real-market transfer. All prior records remain intact.

## EXP-010 Gaussian moment closure — Issue #31

- Hypothesis: propagating iid encoded innovation uncertainty through the frozen EXP-009 quadratic map substantially corrects point-recursion error; a separate gate compares practical value against affine recursion.
- Scope: reproduce one train125/350 mean fit, freeze/hash, estimate one centered residual covariance, validation126/75, fresh test129/75; unchanged simulator and all mean components. [Derivation, fixed protocol and actual results](exp-010.md).
- Metrics: conditional/native realized errors and biases, severe/complementary subsets, residual diagnostics, covariance PSD/magnitude checks and one root130 bootstrap. No predictive-distribution scores or new state probes.
- Stopping rule: code/protocol freeze, persist validation before fresh test, evaluate once, retain all outcomes, validate/document and open focused PR regardless of result; no tuning or alternatives.
- Results: all 302 checked parameters matched exactly. Both gates passed: closure/point h4/h12 ratios .945604/.336129; closure/affine .858537/.882039. H12 reduction versus point 66.3871%, paired 95% interval [65.6333%,67.1450%]; versus affine 11.7961% descriptively. Forecasts/covariances valid; nonzero residual correlations, remaining conditional bias and no h1 benefit retained. Root 129 inspected.
- Limitations: approximate Gaussian closure/iid residual law, fixed observed encoding rather than known true state, one fit/world, no cause isolation of EXP-009 failure, global stability, parameter uncertainty, distribution calibration, causal scenarios or real-market validity. All prior records remain intact.

## EXP-011 twenty-history Gaussian moment propagation — Issue #33

- Hypothesis: moment propagation beats same-budget affine recursion in at least two of three twenty-history fits; a separate mechanistic signal tests correction of point recursion.
- Scope: unchanged threshold world and methods, training131/132/133 each20 histories, validation126/75, fresh test134/75. [Fixed protocol](exp-011.md).
- Metrics: conditional/native realized errors, biases, severe/complementary subsets, frozen parameters, residual/covariance/rollout diagnostics, per-root and median/range summaries; one root135 paired whole-history practical bootstrap.
- Stopping rule: freeze code/protocol, persist all validation before fresh test, evaluate once, retain failures, document/validate and open focused PR regardless of result. No additional budgets, tuning or variants.
- Results: primary practical signal failed (0/3 roots); separate mechanistic signal passed (3/3). Median h12 reduction versus affine 0.9376%, paired 95% interval [−2.6893%, 3.2549%], including zero. Root 132 worsened versus affine; root 133 missed the 5% threshold. All forecasts/covariances valid, remaining biases/residual dependence and mixed subset scores retained. Root 134 inspected; no retuning.
- Limitations: three training samples, fixed representation/readout, Gaussian/Markov/iid assumptions, finite sampled rollouts, one synthetic mechanism. No paired full-data retention, scarcity causality, adequate absolute accuracy or real-market validity established.

## EXP-012 causal reliability monitor — Issue #35

- Hypothesis: an A-trained model's residual score detects both existing shifted worlds with low A false alerts; individual prediction reliability is a separate descriptive question.
- Scope: one A136/350 model and training residual/marginal moments, independent A137/75 calibration, frozen tests A138/B139/C140 each75 histories. [Fixed protocol and derivations](exp-012.md).
- Metrics: causal matched-timestamp scores, per-origin alert fractions, world AUROCs, conditional/realized forecast errors, alert-group risk, calibration-cutoff risk–coverage, within-world Spearman and one root141 independent-history C-minus-A alert bootstrap.
- Stopping rule: freeze code/protocol, persist fits/calibration before tests, mark inspected/evaluate each once, retain all outcomes, document/validate and open focused PR regardless of result. No adaptation, threshold tuning or alternatives.
- Results: primary residual detection failed; A/B/C alerts 6.0457%/12.5297%/17.7900%, with both shifted-world 50% requirements missed. Marginal comparator also failed, despite higher empirical world AUROCs. Residual C-minus-A alert contrast 11.7443 percentage points, independent-history 95% interval [8.0913,15.3616], excludes zero but does not rescue the gate. Weak within-world score/error associations, poor retained absolute accuracy and conditional/realized reversals remain documented. Roots 138/139/140 inspected; no adaptation or tuning.
- Limitations: shifted stationary marginals confound dynamics-specific detection; distribution discrimination need not identify inaccurate individual forecasts. No change-point, causal, posterior structural uncertainty, calibration-sample uncertainty or real-market claim.

## EXP-013 competing predictive world models — Issue #38

- Hypothesis: causal likelihood weighting improves h12 conditional spread RMSE by at least 5% versus A-only and equal averaging in both B/C, with at most 5% degradation versus A-only in A.
- Scope: three fixed existing candidates on train 142/143/144, descriptive validation 145/146/147, fresh tests 148/149/150, one centered training scoring covariance each and C Gaussian moment closure. [Fixed protocol](exp-013.md).
- Metrics: conditional/native realized errors, each gate criterion, weights/entropy/argmax accuracy, within-world entropy/error Spearman and one root 151 independent-world whole-history bootstrap.
- Stopping rule: freeze implementation/protocol, persist fits before evaluation and all validation before inspected fresh tests, evaluate once, retain all outcomes, document/validate and open focused PR regardless of outcome. No tuning or adaptation; Issue #37 remains deferred.
- Results: practical gate failed. Weighted/A-only h12 ratio 1.537966 in A exceeded 1.05; B weighted/equal 1.074130 missed .95, while B weighted/A and both C criteria passed. Equal-world B/C h12 reduction 7.5498%, independent-world whole-history 95% interval [5.2193%, 9.8886%], excludes zero but cannot rescue the failures. All forecasts/covariances valid, zero numerical failures, three fits only; roots 148/149/150 inspected. Matching label-assisted candidates remained stronger; B/C weight ambiguity and nonuniform entropy/error associations retained.
- Limitations: closed candidate set includes trained examples of every test world; unequal classes/training distributions, approximate dependent scoring densities and Gaussian closure. No posterior calibration, unseen-law identification, causal discovery, parameter uncertainty or real-market claim.

## Phase II closure — Issue #40

- Question: what did EXP-008–013 establish about interacting/nonlinear dynamics, innovation uncertainty, limited data and structural reliability?
- Scope: append a synthesis to the existing document, preserve all Phase I text and original records, and update only narrow status documentation/current AGENTS boundary. No experimental work or Issue #37 implementation.
- Verification: static quantitative/protocol/gate/link cross-checks, byte-for-byte preservation of original records/source/artifacts, focused diff review and `git diff --check`; no dependency installation, tests or frontend checks.
- Stopping rule: complete static verification, open one focused PR, report the commit and stop regardless of the retained results.
- Results: Phase II concluded. Coupled-world forecast/alignment and full-budget Gaussian-closure gates passed; quadratic point recursion, limited-data practical closure, stationary mismatch detection and closed-set weighting gates failed. Positive diagnostic/bootstrap contrasts do not rescue those failures. [Evidence and verification details](research-synthesis.md#phase-ii-research-synthesis--exp-008-through-exp-013).
- Limitations/current status: affine recursive RRR remains a simple limited-data reference; closure is useful in the studied full-budget nonlinear setting. General structural/individual reliability, causal identification, parameter uncertainty, calibration and real-market validity remain unresolved. Issue #37 is independent and deferred; a separately authorized review is optional, with no new protocol or work started.

## 4. Evaluation and failure analysis

- Hypothesis: any observed benefit persists across held-out histories and predeclared stress scenarios.
- Scope: robustness and failure analysis; hidden states may diagnose stress discrimination during evaluation only. Do not use test findings for further tuning without a new held-out test set.
- Metrics: evaluation-only hidden-state recovery, stress discrimination, and conditional response fidelity as evidence about state/mechanism understanding; forecast error by horizon/regime is complementary. Report variability across seeds/scenarios. Neither forecast superiority nor low latent loss alone establishes understanding.
- Stopping rule: report the predeclared comparisons, uncertainty, and failure cases, including inconclusive outcomes.
- Results: Phase I completed fixed-world evaluation; Phase II completed bounded interacting/nonlinear and stationary-world mismatch/weighting comparisons. Their retained failures prevent a general robustness or individual-reliability conclusion; unseen-law and temporal regime-change robustness remain unestablished.
- Limitations: synthetic distribution shifts are finite and designed; robustness here does not demonstrate real-market transfer.

## 5. Further uncertainty and scenario reasoning — contingent

- Hypothesis: only after predictive value is established, model outputs may support useful uncertainty/scenario reasoning about synthetic portfolio risk.
- Scope: propose a bounded follow-up; consider Metis integration only after evidence warrants it. No Metis modifications are authorized now.
- Metrics: propose calibration, interval coverage/sharpness, and scenario sensitivity against simple references before implementation.
- Stopping rule: proceed only with an explicit hypothesis, evaluation design, and bounded decision threshold; otherwise retain this as a proposal.
- Results: EXP-006/007 implemented marginal uncertainty and a scalar cumulative-spread diagnostic. Structural/parameter uncertainty, conditional/joint calibration and portfolio scenario reasoning remain unresolved.
- Limitations: synthetic calibration does not imply valid investment decisions or causal counterfactuals.

## EXP-014 immediate-target JEPA contrast — Issue #42

- Hypothesis: emphasizing the next observation improves linearly accessible liquidity information without materially worsening fundamentals under the fixed original recipe.
- Scope: exactly three treatment seeds201/202/203, repeated next-observation target, original frozen checkpoints, fixed RRR/statistical references, train101/350 and descriptive validation102/75, fresh test152/75. [Frozen protocol](exp-014.md).
- Metrics: matched-seed liquidity ratio≤.80, fundamental ratio≤1.05, BA≥.95 and no collapse for at least2/3; separate compact-usefulness diagnostic, native/conditional errors, embedding checks and only bootstrap153/2000 paired whole-history draws.
- Stopping rule: freeze code/protocol, retain all three runs and validation before one common test, retain every failure/outcome, document/verify and submit one focused PR, then stop. No tuning, extra seeds, alternatives or follow-on issue.
- Results: primary target-effect gate failed, 1/3 seeds. Liquidity improvements were 33.5400% / 8.9568% / 12.6066%; all fundamental safeguards, BA and noncollapse checks passed. Median paired reduction 12.6066%, descriptive paired whole-history 95% interval [9.4971%, 15.4748%], excludes zero but does not rescue the gate. Separate compact-usefulness signal also failed (treatment 1/3, original 0/3); both RRRs passed. Seed203 worsened fundamental and all conditional errors. Exactly three runs completed without failures; test152 is inspected. Full metrics, hashes and costs are in the [record](exp-014-results.json).
- Limitations: repeated targets change covariance/noise/support as well as temporal information; affine probe accessibility is not all information. No proof of persistence bias, causal or real-market claim. Issue #37 remains independent; no further research is authorized.

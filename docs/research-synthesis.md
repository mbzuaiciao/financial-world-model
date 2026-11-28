# Phase I research synthesis — EXP-001 through EXP-007

## Research motivation

Can a machine learn a compact, economically useful model of an uncertain financial world from limited observations, when its underlying mechanisms are not known in advance? The aim is not to forecast every realized price or to assume that a model is the truth. It is to learn a defensible approximation of state and dynamics, quantify what remains uncertain, and eventually reason about conditional portfolio outcomes. Economic inductive biases may help when data are scarce, but their value must be tested rather than assumed. Finance is our testbed; JEPA is one candidate methodology, not the research objective.

**Phase I is complete.** Seven experiments establish useful statistical inference, compact predictive representations, shared recursive mean dynamics and bounded predictive-uncertainty diagnostics in the original stipulated world. The retained failures and simple-reference comparisons limit claims about data scarcity, identified economic mechanisms and reliable financial reasoning; a general financial world model has not been established.

## 1. The world we specified, not the world we discovered

The [canonical specification](mathematical-foundations.md) defines a stationary weekly linear Gaussian state-space model:

```text
q_t = (f_t, l_t)^T
q_(t+1) = A q_t + ε_(t+1),   A = diag(0.95, 0.50)
q_0 ~ N(0,I),                Q = diag(0.0975, 0.75)
y_t = c + H q_t + η_t,       c = (100,0,0)^T
H = [[30,30], [1,0.2], [0.2,1]]
R = diag(9,0.0625,0.0625)
```

The independent Gaussian process innovations and measurement errors have zero means and covariances Q and R, respectively. The two dimensionless state components have stationary unit variance. The observer sees a credit spread in basis points and noisy equity-stress and bid-ask-stress proxies in proxy units, not the hidden states. These proxies are deliberately informative about different state directions; they are not actual equity returns or quoted bid-ask spreads. The simulator and its [verification](simulator.md) implement these assumptions, including unclipped Gaussian spreads.

A unit initial displacement along either state direction gives the same conditional mean spread of 130 bp, 30 bp above the 100 bp reference. After h weeks, the expected excess is 30 × 0.95^h or 30 × 0.50^h bp; their half-lives are approximately 13.51 and 1 week. This is a mathematical deduction from stipulated dynamics, not evidence about how real credit markets behave. The distinction matters for risk because two identical immediate marks can imply different subsequent paths.

The simulator supplies the state count, labels, dynamics and observation map. The observation-only learners are not given the equations or labels, but the dimension-two bottleneck is deliberately supplied. The known-parameter Kalman filter is an explicitly information-advantaged reference. Supervised affine state probes use training hidden labels only as separate evaluation diagnostics; their success is not unsupervised discovery or causal shock identification.

## 2. EXP-001 — Inference is not the same as predicting realizations

[Protocol, derivation and full results](exp-001.md) · [Numerical record](exp-001-results.json)

Persistence, separate affine OLS forecasts and the known-parameter Kalman filter were compared using a common four-observation causal window. Both predeclared usefulness signals passed on test root 103.

| 12-week spread RMSE (bp) | Persistence | OLS | Kalman |
| --- | ---: | ---: | ---: |
| Realized future observation | 50.2379 | 38.5314 | 38.5288 |
| Conditional mean given true current state | 32.5254 | 3.1318 | 3.0800 |

OLS reduced realized forecast RMSE relative to persistence by 23.30% (paired whole-history 95% percentile interval [22.09%, 24.51%], above the 5% point threshold). Kalman state RMSEs were 0.1901 and 0.1955, both below the 0.5 state-unit threshold, and balanced accuracy was 0.9867, above 0.80, on the specified relative-dominance subset.

**What this establishes.** Knowing the model structure permits accurate but imperfect state inference. Fitting observation-only affine forecasts also approaches the known-parameter reference in this particular world. A more elaborate predictor is not needed simply to explain these results.

**Why the two errors differ.** The conditional-response target is the noiseless conditional mean given the actual current state, not the realized future observation. Write the latter as this mean plus independent future innovations and measurement noise. For a causal forecast, expected squared error is the sum of expected squared conditional-response error and future-noise variance; the cross-term vanishes under the stipulated model. This identity concerns population MSE, not an exact additive decomposition of sample RMSEs. An accurate conditional mean can coexist with substantial realized forecast error. The Kalman reference knows the true parameters and provides no evidence that a learner independently discovered them. Small finite-sample reversals are retained in EXP-001.

## 3. EXP-002 — A useful representation can still miss important state information

[Protocol, derivation and full results](exp-002.md) · [Numerical record](exp-002-results.json)

The fixed temporal JEPA-style model encodes four observed weeks into two coordinates and predicts an EMA-encoded disjoint next-four-week block. The latent prediction loss is augmented by context variance and covariance penalties. Three prescribed training seeds are compared with their matched initial random encoders and two-component PCA. The final encoders are frozen before fitting affine forecast readouts and separate supervised state probes.

On fresh test root 107, **the primary compact-usefulness signal failed (0/3 seeds)**. All three missed the requirement that each component's state RMSE be at most 1.25 times the raw four-observation probe. Median fundamental RMSE was 0.198979 versus raw 0.191027; median liquidity RMSE was 0.326330 versus raw 0.194840. All three passed the other usefulness criteria (balanced accuracy at least 0.95, conditional 12-week RMSE at most 1.25 times raw OLS, and no flagged collapse).

The separate descriptive benefit thresholds against PCA and random encoders passed: median trained 12-week conditional-response RMSE was 3.248557 bp versus PCA 5.981430 and matched-random median 12.986781 bp, and median per-seed mean state RMSE was no worse than either control. These comparisons do not establish the necessity of JEPA or uniquely attribute the benefit to its prediction objective.

**What this establishes.** The tested training recipe improved over these compact controls, but did not preserve sufficient linearly accessible liquidity information. Healthy variance and covariance rank are not evidence of economic sufficiency. Near-equivalent realized long-horizon forecasts do not imply equivalent state inference.

**Plausible explanation, not an established cause.** Transient state information might receive less useful learning signal because its predictable influence decays rapidly. However, the EMA target, nonlinear encoder, optimization budget and affine probe accessibility could also matter. The experiment does not establish that liquidity information is entirely absent, or that changing the target horizon would fix the deficit. The failed primary result stands.

## 4. EXP-003 — Predictive compression need not lose both timescales

[Protocol, derivation and full results](exp-003.md) · [Numerical record](exp-003-results.json)

Reduced-rank regression (RRR) uses observed inputs and targets to learn a rank-two affine predictor. Rather than maximizing observed variance as PCA does, it finds a compact subspace useful for predicting future observations. The primary target matches the next-four-observation block of EXP-002 in temporal extent, but predicts standardized observations rather than moving latent targets. A fixed next-week RRR is the secondary horizon control. The three existing JEPA encoders are reused without retraining.

The following table uses **only fresh test root 108**, with identical causal origins and evaluation conventions. State RMSEs are in dimensionless state units; conditional spread-response RMSE is in bp. All state estimates except known Kalman use supervised diagnostic probes. Forecasts for compressed representations use separate affine readouts. The raw state probe itself does not make spread forecasts, so raw OLS is shown separately.

| Method | Fundamental RMSE | Liquidity RMSE | Balanced accuracy | Conditional RMSE, 12 weeks (bp) |
| --- | ---: | ---: | ---: | ---: |
| Raw four-observation state probe | 0.192756 | 0.197687 | 0.987133 | — |
| Raw OLS forecast | — | — | — | 3.182652 |
| Known-parameter Kalman | 0.192692 | 0.197619 | 0.987355 | 3.122422 |
| Four-week RRR | 0.192858 | 0.200396 | 0.986921 | 3.150848 |
| One-week RRR | 0.192892 | 0.200399 | 0.986940 | 3.151252 |
| Frozen JEPA (metric-wise seed median) | 0.202729 | 0.330160 | 0.974677 | 3.309929 |
| PCA (two components) | 0.361967 | 0.714470 | 0.893341 | 5.879956 |

Balanced accuracy refers only to origins with |f_t − l_t| ≥ 0.5, not all origins. Both RRRs passed the original state, accuracy, conditional-response and noncollapse usefulness criteria. Four-week RRR reduced liquidity RMSE by 39.30% relative to the median frozen JEPA, exceeding the predeclared 20% threshold; the paired whole-history 95% percentile interval was [37.58%, 41.48%]. The median is recomputed across the three fixed encoders in each bootstrap draw. All three frozen JEPA encoders again missed the liquidity-state criterion.

The primary comparative signal passed. The next-week target did not improve liquidity recovery; the raw-state probe remained slightly better than RRR. RRR did not dominate realized forecasts. For example, at 12 weeks, four-week RRR's realized spread RMSE was 39.485654 bp, while the frozen JEPA median was 39.475227 bp. These are small sample differences in noisy outcomes, not evidence of population superiority. The result supports the feasibility of compact predictive state representations in this world, not a general ranking of neural and linear methods.

## 5. Why rank two is mathematically sufficient here

Let X denote the centered four-observation window, and let Y denote a centered future observation block. Under the specified linear Gaussian model, the conditional mean state given X is an affine function of X (linear after centering). Write it as M X using column-vector notation. Then

```text
E[Y | X] = G M X
G = [H A; H A²; ...; H A^k]
```

Here G stacks the future observation maps for a k-week target; channel scaling changes the coordinate basis but not the rank. The product has rank at most two because it factors through the two-dimensional conditional mean state. H has full column rank and A is invertible, so G has full column rank already for k = 1. A left inverse of G can therefore recover the conditional mean state from the population optimal conditional prediction. This is sufficiency for conditional mean prediction and, in the fixed Gaussian model, for the current-state posterior with the shared known covariance schedule. It is not exact recovery of the hidden realization or identification of its economically named axes.

The empirical rank-two fit is not supplied M or G. With row-oriented centered training matrices, RRR first fits unconstrained OLS, B, then computes the best rank-two approximation of its fitted outputs X B. The leading right singular vectors V2 give encoder B V2 and decoder V2^T. The OLS residual is orthogonal to the design column space; truncating the fitted outputs therefore minimizes rank-constrained residual sum of squares, unlike indiscriminately truncating B. This is a mathematical result about the chosen objective. Finite-sample estimation and target weighting can still affect state accessibility.

Together, the population argument and EXP-003 rule out the necessity of the particular liquidity deficit observed in EXP-002 for two-dimensional predictive compression in this stipulated world. They do **not** isolate a causal effect of the JEPA loss, architecture, EMA, optimization or nonlinear probe accessibility. The horizon comparison changes the RRR objective only; it does not intervene on JEPA.

## 6. EXP-004 — A shared transition can support recursive means

[Protocol, derivation and full results](exp-004.md) · [Numerical record](exp-004-results.json)

EXP-004 froze the four-week EXP-003 RRR encoder and fitted one observation-only affine transition and one predictive next-observation readout:

```text
z_(t+1) ≈ F z_t + b
y_hat_(t+1) = G z_t + d
```

For horizon h, apply F,b exactly h−1 times, then G,d once. The readout predicts the next observation; it is not an instantaneous measurement equation. No future observation is assimilated. The direct one-week RRR reference reuses this readout, so h=1 equality is a correctness check, not independent evidence of usefulness.

On test root 110 the feasibility gate passed: F was stable and conditional recursive/direct spread-RMSE ratios were **0.998976 / 0.995602 at h=4/12**, each within the predeclared 1.25 tolerance. Eigenvalues were **0.949544 / 0.497495**, close to the stipulated slow/fast modes. Their implied half-lives were **13.388050 / 0.992807 weeks**. Realized forecasts did not uniformly improve: at h=12 recursive spread RMSE was **39.263802 bp**, slightly worse than direct RRR's **39.260432 bp**. Small nonzero residual correlations and growing errors against future encoded windows remain documented; latent-window errors are not true economic-state errors.

**Mathematical deduction versus evidence.** If an exact state changes coordinates by an invertible T, its transition becomes TAT⁻¹ and has the same eigenvalues. An observed finite-window encoding need not be an invertible transform of the true state or be Markov: the oldest measurement is dropped and a new noisy one arrives. Thus this close spectrum is empirical evidence of approximate mean timescales in this fit, not identification of fundamental/liquidity axes or proof of state sufficiency. The experiment established recursive conditional-mean feasibility, not a learned generative noise model.

## 7. EXP-005 — Comparative sample efficiency can coexist with failed retention

[Protocol, learning curves and full results](exp-005.md) · [Numerical record](exp-005-results.json)

Across three independent training roots, each nested budget independently relearned preprocessing, rank-two four-week RRR, transition, readouts and evaluation probes. The fixed primary question was retention at **N=20**, relative to the same training root's N=350 model on the same test root 115. At least two of three roots had to be stable, keep both state-probe errors and every h=1/4/12 recursive conditional error within 1.25 times the full-data errors, and have two positive stable modes within absolute tolerances 0.10/0.03 of the fast/slow stipulated eigenvalues.

**Primary retention failed: 0/3 roots.** Every N=20 root failed h=1 conditional retention despite stability and acceptable eigenvalue errors. Root 113 also failed liquidity retention. Stable near-correct spectra therefore did not guarantee accurate conditional prediction. At small budgets, RRR liquidity recovery was worse than the separate supervised raw-window probes; the supplied bottleneck did not automatically improve state estimation.

The **separate** comparison against same-budget raw OLS passed its descriptive ≥5% median h=12 conditional-RMSE reduction criterion: **18.9713%**, paired whole-history 95% interval **[15.6666%, 22.1726%]**. Root 113 slightly favored raw OLS; this is limited method-pair evidence, not uniform advantage or successful full-data retention. Recursive versus direct RRR was mixed too: at N=20 recursion worsened h=12 conditional error for roots 112/113 and improved it for 114. Compression and shared dynamics are not causally isolated by these comparisons.

The learning curves improved overall with more histories but were not monotone. Root 112's recursive h=12 conditional RMSE worsened from **3.869955 bp at N=20 to 5.002233 bp at N=50**, even as state recovery improved. N=50 passed **2/3 descriptive retention gates**, which cannot rescue the predeclared N=20 failure or establish a minimum sufficient sample size. Independently simulated stationary histories are not scarce calendar-time observations from one nonstationary market; the experiment supplies no real-finance data requirement.

## 8. EXP-006 — Joint likelihood estimation did not improve the mean gate

[Protocol, Gaussian/EM derivations and full results](exp-006.md) · [Numerical record](exp-006-results.json)

At the same twenty-history budget, EXP-006 fitted a two-state linear Gaussian model from observations alone: a shared transition, instantaneous observation map/intercept, process and measurement covariances, and initial distribution. Each training root used one prescribed PCA initializer and exactly **30 EM updates**, with fixed covariance eigenvalue floor **1e-6**. Kalman filtering and RTS smoothing supplied training posterior moments; smoothing never entered causal evaluation. Unlike the predictive RRR readout, an instantaneous measurement map requires h transitions before predicting y_(t+h).

On root 117 the **primary mean gate failed 0/3**. The gate required stable F, at least 5% lower h=1 conditional RMSE than same-root recursive RRR, and no more than 1.25 times its error at h=4/12. Median paired h=1 relative reduction was **−19.9041%**, interval **[−22.5448%, −17.4269%]**: the contrast favored recursive RRR. All fitted transitions were stable, but slow persistence was underestimated. State probes improved liquidity relative to RRR while worsening fundamentals; supervised raw probes and known Kalman were better on both components.

The separate marginal-uncertainty diagnostic passed **3/3**: each fitted root's nominal **90%** spread-interval coverage lay in **[0.85,0.95]** at all horizons. Yet intervals were wider and every learned marginal spread NLL was worse than the corresponding train-residual raw OLS Gaussian reference and known Kalman. Adequate pooled coverage did not establish better predictive distributions or conditional means.

Training log likelihood increased only **0.013663–0.019091** in standardized observation coordinates. Repeated R-floor applications and these tiny gains are diagnostic observations, not isolated explanations of failure. Initialization, local optimization, noise decomposition, floor constraints, finite data, fixed update budget and learned-prior reset could matter; this experiment does not identify their effects. It does not show that EM or probabilistic state-space models are inherently inferior. There was no restart, extra iteration or rescue fit.

## 9. EXP-007 — Useful uncertainty need not require changing means

[Protocol, covariance derivations and full results](exp-007.md) · [Numerical record](exp-007-results.json)

EXP-007 preserved the recursive RRR means, verifying exact EXP-005 parameter parity. It fitted a centered joint covariance C of same-step encoded innovations u and next-spread residual e. Future joint residual blocks were approximated as zero-mean Gaussian and independent across weeks, retaining within-step u/e correlation. The initial **encoded** state was fixed, with zero conditional covariance; this is not a claim that the true economic state is known. Unresolved state/measurement effects remain in the residual law and may violate its assumptions.

For spread at horizon h, the mean remains h−1 transitions followed by the predictive readout. If P₀=0 and P_j=F P_(j−1)Fᵀ+C_uu, its variance is gP_(h−1)gᵀ+C_ee. Week one has variance C_ee alone. The full future-spread covariance follows by mapping independent weekly [u;e] blocks through the frozen dynamics. Cross-horizon covariance includes both shared earlier innovations and the same-step e_j/u_j cross term propagated to later spreads. Neither another observation variance nor a latent posterior is added.

The direct comparator uses **identical means** with an **uncentered** training forecast-error second-moment matrix across all future weeks. This distinction from centered joint residual covariance is intentional; the direct moment includes squared mean bias. Its diagonal supplies marginals and its full matrix supplies the cumulative-sum variance. Raw OLS Gaussian marginals and known Kalman remain separate references.

On root 119, **provisional covariance feasibility passed 3/3**: propagated coverage lay in [0.85,0.95] at all h=1/4/12, and h=12 marginal NLL was no more than **0.01 nats/observation** above the same-mean direct baseline. Mean preservation is correctness, not an improvement. The median paired h=12 NLL excess was nevertheless **+0.000313819 nats/observation**, interval **[+0.000207608,+0.000395346]**, favoring direct residual covariance in this contrast. This is descriptive test-sample variation, not a significance or equivalence claim.

Direct residual covariance had slightly lower h=12 marginal NLL **and cumulative spread-sum NLL for every root**. Full-matrix discrepancies were mixed: propagation was closer to the test uncentered second moment for root 112 and farther for 113/114. Residual lag/current-encoding dependence remained. The cumulative diagnostic is a sum of weekly observed spread levels in **bp-weeks**, not P&L or a portfolio scenario. Passing marginals, cross-horizon covariance accuracy and calibration of a full conditional joint distribution are distinct properties. This experiment establishes neither joint/conditional calibration nor parameter/model uncertainty.

## 10. Phase-level evidence and scientific interpretation

The following outcomes use each experiment's own predeclared question and initially fresh test histories. They are not a pooled ranking across different test roots. Every original threshold and negative result remains in the linked source records.

| Experiment | Primary outcome | Separate or complementary finding | What remains limited |
| --- | --- | --- | --- |
| EXP-001 | Statistical improvement and known-Kalman state signals passed. | Raw OLS approached known filtering; realized errors remained much larger than conditional errors. | Parameters supplied to Kalman; recovery imperfect; no need for a more elaborate predictor established. |
| EXP-002 | Compact usefulness failed, 0/3 neural seeds, due to liquidity. | Descriptive benefit over matched random/PCA passed without collapse. | Objective/architecture/EMA/optimization/probe-accessibility causes unresolved. |
| EXP-003 | Four-week RRR usefulness and liquidity comparison passed. | One-week RRR did not improve liquidity; raw probes remained slightly better. | Compression feasible here; no isolated explanation of JEPA failure or uniform forecast dominance. |
| EXP-004 | Shared affine recursive-mean feasibility passed. | Close spectra; realized improvements nonuniform; residual dependence remained. | No economic-axis identification, Markov proof or learned noise model. |
| EXP-005 | N=20 retention failed, 0/3 training roots. | Separate h=12 conditional comparison against raw OLS passed; N=50 descriptive retention passed 2/3. | Nonmonotonic curves, weak small-budget liquidity recovery, finite fixed training samples. |
| EXP-006 | Jointly fitted Gaussian mean gate failed, 0/3. | Marginal coverage diagnostic passed 3/3 despite wider intervals and worse NLL. | Tiny likelihood gains/floor applications do not isolate causes or establish convergence/class inferiority. |
| EXP-007 | Fixed-mean propagated covariance feasibility passed, 3/3. | Same-mean direct covariance had better h=12 marginal and scalar-sum NLL for every root. | Mixed matrix errors and residual dependence; no demonstrated covariance superiority or joint calibration. |

### Deductions, evidence, hypotheses and open questions

| Epistemic status | Phase I conclusion |
| --- | --- |
| Mathematical deduction | Supplied mechanisms can give identical immediate spread widening and different conditional paths; population future-observation means factor through two state directions. |
| Mathematical deduction | Similarity preserves an exact state's eigenvalues; independent joint residual blocks imply the analytic covariance map used in EXP-007. Neither deduction validates a fitted finite-window approximation. |
| Experimental evidence | Simple statistical references are strong in this world. RRR preserves useful state information and supports recursive means at the full-data budget. |
| Experimental evidence | Predictive compression retained more liquidity information than the fixed JEPA candidate, but did not retain all full-data accuracy at the small primary budget. |
| Experimental evidence | A shared low-dimensional method can beat same-budget raw OLS on one conditional forecast contrast while failing state/dynamics retention and sometimes losing to direct RRR. |
| Experimental evidence | Likelihood improvement, stability and adequate marginal coverage can coexist with worse conditional prediction or NLL; direct residual uncertainty remains a strong simple comparator. |
| Hypothesis | Temporal prediction can underweight transient economically important information; the particular JEPA deficit has several unresolved explanations. |
| Hypothesis | A controlled richer economic interaction could expose limits hidden by the current favorable world; no outcome or preferred model is established for that world. |
| Unresolved scientific questions | Which representations/dynamics remain useful when mechanisms interact, structure is uncertain, data are scarce or the distribution changes? What supports semantic, conditional/joint or economic decision validity? |

### How the evidence changed our understanding

**Financial world models.** The work progressed from strong statistical inference to compact predictive coordinates, a learned recursive mean transition, and bounded stochastic extensions. These are implemented capabilities in a stipulated world. Accurate dynamics, state estimation, predictive uncertainty and economic reasoning require separate evidence: a forecast can miss liquidity information; a close spectrum can fail short-horizon accuracy; a covered interval can have worse NLL. Economic reasoning would additionally require meaningful mechanisms and defensible assumptions for decisions/interventions, which these evaluations do not establish.

**Inductive bias.** Rank two and shared affine dynamics are useful constraints here because the supplied simulator is linear Gaussian with informative proxies and two state directions. This is an advantage designed into the setting, not learned discovery of structure. EXP-005's separate comparative pass supports a narrow variance/structure tradeoff hypothesis, while its retention failure prevents a broad small-sample-success conclusion. EXP-006 shows that a more coherent generative objective alone did not secure better means under its fixed recipe. Neither outcome licenses a general linear-versus-neural or deterministic-versus-probabilistic ranking.

**Data scarcity.** More independent histories generally helped, but no monotone universal sample requirement was established. All preprocessing/representations/dynamics were relearned within each budget, so small-budget results cannot borrow full-data accuracy. Independent stationary histories provide controlled repeated learning problems, with limited training-realization variation; they do not capture calendar-time scarcity, regime change or structural breaks in financial markets.

**Predictive uncertainty.** Marginal intervals measure one observed variable at one horizon; cross-horizon covariance governs aggregates; conditional/joint calibration concerns the distribution given the available information, across future outcomes. A pooled coverage band cannot validate all three. Direct second moments provide a simple empirical uncertainty comparator around unchanged means; analytic propagation is a feasible alternative whose additional structure has not demonstrated superiority. Neither accounts for uncertainty about fitted parameters or the model class itself.

The distinction between predictable and economically important information remains central. Liquidity can matter for immediate funding, liquidation and mark-to-market losses even if its predictable influence dissipates quickly. That motivates direct state/mechanism diagnostics alongside forecasts. No experiment tested consequences for actual portfolio decisions or identified causal shocks.

## 11. Evaluation conventions and the limits of paired evidence

| Experiments | Training data / representation treatment | Initially fresh test root |
| --- | --- | --- |
| EXP-001 | Root 101, 350 histories; fitted statistical references and separate supervised diagnostics. | 103 |
| EXP-002 | Root 101, 350 histories; fixed neural training seeds 201/202/203, matched initial controls/PCA. | 107 |
| EXP-003 | Root 101, 350 histories; exactly two RRR objectives, existing frozen JEPA encoders. | 108 |
| EXP-004 | Root 101, 350 histories; frozen four-week EXP-003 RRR, new affine dynamics/readouts. | 110 |
| EXP-005 | Roots 112/113/114, nested first-N budgets 5/20/50/350; every budget independently fitted. | 115 |
| EXP-006 | First 20 histories of each root 112/113/114; all training weeks for EM, same-budget RRR/raw reference refits. | 117 |
| EXP-007 | Same first-20-history samples; refit then freeze EXP-005 means, covariance estimation only afterward. | 119 |

All histories have **100 observations**. Common validation is root **102 / 75 histories**, reused rather than a new confirmatory sample. Each test root contains **75 independent histories**. Causal forecast evaluation uses four observations ending at t=3..87 inclusive (**85 origins/history**, **6,375/test split**), with h=1/4/12 and final target at week 99. Adjacent encoded transition/residual pairs use t=3..86 (**84/history**); no pair crosses histories. EXP-006 uses full training-history likelihood and training-only smoothing, while evaluating four-week causal filters reset to the learned initial prior, which need not be stationary. Known Kalman resets to its supplied stationary prior. Equal training-history budget does not imply identical use of within-history observations.

Preprocessing and ordinary fitting use training observations only. Hidden states enter separate supervised probes or evaluation, never ordinary representation, transition or forecast inputs. EXP-004/007 fit no state probes. EXP-007 fixes the observed encoding for stochastic rollout; its zero initial encoded covariance does not remove economic-state uncertainty. Probes can show linearly accessible label information because labels exist in this simulator; they do not establish unsupervised semantic discovery.

**Test roots 103/107/108/110/115/117/119 are all inspected.** No cross-root contrast in this synthesis is treated as paired evidence. A positive result in one experiment and a negative result in another describe different questions/configurations/test samples; they are not a controlled causal attribution of method components.

Where reported, percentile intervals resample **whole test histories**, keeping all 85 dependent origins, with **2,000 draws** and linear percentile interpolation. EXP-001/003/004/005/006/007 use bootstrap roots **106/109/111/116/118/120**, respectively; EXP-002 reports seed variation without a bootstrap interval. Neural seed ranges describe initialization/shuffle variation on fixed training histories; EXP-005's three training roots describe limited training-realization variability. Neither is a confidence interval or an ensemble. The later bootstraps use the same selected test histories for all compared roots/methods and recompute the paired root median within each draw; they condition on the fixed training samples and simulator and exclude parameter/model uncertainty. These distinctions prevent pseudo-replication of overlapping windows and overstatement of the available evidence.

## 12. Phase I conclusion and possible Phase II directions

**Phase I is concluded in the original fixed linear Gaussian synthetic credit world.** It established a reproducible progression from inference to representation, shared mean dynamics and limited uncertainty diagnostics, while retaining the failed JEPA compact-usefulness, small-budget retention and joint-EM mean signals. It did not establish a generally reliable financial world model. Additional rescue runs solely to improve these negative results are not part of the conclusion.

The current **best-supported minimal research reference is a recursive RRR mean with direct residual second moments as a simple uncertainty comparator**, alongside raw OLS, direct RRR and information-advantaged known Kalman controls. This is a phase-level synthesis of evidence, not a uniform winner on every state/forecast/uncertainty metric. Propagated covariance is a feasible alternative, not demonstrated superiority. **No model is selected for deployment.**

The original objective remains learning useful financial dynamics under scarcity and uncertainty, with finance as the testbed and JEPA one candidate method. Three possible Phase II directions are outlined below; none is an experimental protocol, implementation commitment or follow-on issue:

1. **Richer synthetic economic interactions — preferred candidate for consideration.** Introduce one controlled interaction to ask whether the current reference retains useful representations and dynamics when the stipulated mechanisms affect one another. A fixed off-diagonal transition is still linear Gaussian and could be an intermediate structural test; it is not evidence of actual nonlinear dynamics. Nonlinear or regime-dependent interaction would require a separately specified stable data-generating process. Preference for this direction is a research judgment about the next missing evidence, not an experimental finding. No numerical parameters or implementation are chosen here.
2. **Structural uncertainty and model reliability.** Ask how to recognize unreliable predictions when assumptions, observation quality or dynamics are uncertain, and how parameter/model uncertainty differs from the innovation uncertainty already scored. Conditional/joint calibration and reliability under changed structure remain scientific questions. This direction specifies no uncertainty model, shift scenario or evaluation protocol.
3. **A separate bounded JEPA investigation.** Ask which aspect of the fixed recipe limited linearly accessible liquidity information, recognizing competing objective, EMA, optimization, architecture and probe-accessibility explanations. This would require a separately justified comparison; the horizon control in RRR does not isolate a JEPA mechanism. It is optional scientific investigation, not a requirement to rescue JEPA or a reason to defer simpler alternatives.

Still missing across these directions are semantic identification, richer dynamics, structural/parameter uncertainty, conditional/joint calibration, interventions/scenario reasoning and real-market evidence. Portfolio-risk or Metis integration remains contingent on relevant evidence. Any future work requires separate authorization and its own hypothesis, stable assumptions, protocol and stopping rule; this document starts none.

## 13. Source integrity and documentation verification — Issue #25

This synthesis interprets existing committed results only. Original hypotheses, protocols, exact outputs, negative findings, checkpoints and experiment verification records remain authoritative and unchanged: [EXP-001](exp-001.md) / [JSON](exp-001-results.json), [EXP-002](exp-002.md) / [JSON](exp-002-results.json), [EXP-003](exp-003.md) / [JSON](exp-003-results.json), [EXP-004](exp-004.md) / [JSON](exp-004-results.json), [EXP-005](exp-005.md) / [JSON](exp-005-results.json), [EXP-006](exp-006.md) / [JSON](exp-006-results.json), [EXP-007](exp-007.md) / [JSON](exp-007-results.json). See the [mathematical foundations](mathematical-foundations.md) and [milestones](milestones.md).

Editorial decisions: preserve the earlier synthesis's substantive EXP-001–003 claims and rank argument; replace the now-completed affine-dynamics proposal and stale scarcity/uncertainty status with actual results; distinguish primary failures from separate passes; state a minimal reference without deployment/model-class claims; label Phase II preferences as proposals and choose no parameters/protocol. No original record is rewritten to reconcile results or improve their narrative.

Static verification checked 69 rounded numeric values against full-precision JSON and supporting Markdown, 106 decision/protocol assertions, and 59 local-link occurrences. The audit confirmed all 14 original experiment Markdown/JSON files byte-for-byte unchanged and preserved the earlier synthesis’s substantive sections 1–5 exactly. `git diff --check` passed; the diff contains only this synthesis, README, milestone status and the current AGENTS research boundary. Gates, split/seed identifiers, units and mathematical conventions were cross-checked against the canonical specification and source notes. No material numerical discrepancy was found in the claims summarized here. One pre-existing README setup discrepancy remains outside this narrow status update: it says NumPy is the only runtime dependency and PyTorch is deferred, whereas EXP-002 documents adding PyTorch and the current project declaration includes it. This does not alter any scientific claim or justify changing dependencies/records in this issue.

No simulator call, experiment, model fitting, dependency installation, test suite, frontend build, visual or accessibility check was performed for Issue #25. Static document/record verification is not experimental replication. Stop after verification and the focused PR; no EXP-008 or Phase II implementation is started.

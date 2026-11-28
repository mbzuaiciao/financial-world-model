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

---

# Phase II research synthesis — EXP-008 through EXP-013

## Closure, objective and evidence boundary — Issue #40

**Phase II is concluded.** This appendix consolidates interacting and nonlinear dynamics, innovation propagation, limited-data behavior, structural mismatch and competing predictive models. The Phase I text above, including its historical decisions and verification record, is preserved verbatim. Its proposed Phase II directions describe the position at that earlier closure; the completed evidence and current boundary are recorded here. This concludes a phase, not the project or the broader scientific objective.

The objective remains learning a useful approximation of financial state and dynamics from limited observations when the underlying mechanisms are uncertain, eventually supporting defensible conditional reasoning. Finance is the testbed; JEPA is one candidate method. These experiments extend synthetic conditional prediction and reveal limits of reliability diagnostics. They do not establish generally reliable financial reasoning, economic identification or portfolio usefulness.

[Issue #40](https://github.com/mbzuaiciao/financial-world-model/issues/40) authorizes documentation only. The stopping rule is to reconcile the six existing Markdown/JSON records, cross-check numerical claims, gates, protocols and links, confirm source/artifact and Phase I preservation, review the focused diff, open one PR and stop. There is no active experimental authorization, new result generation, failure rescue or follow-on issue. [Issue #37](https://github.com/mbzuaiciao/financial-world-model/issues/37) remains deferred and independent.

## 1. What changed in the stipulated worlds

World A is the original independent linear Gaussian world. World B adds directed liquidity-to-fundamental coupling while preserving the original process/measurement noise and observation map. World C adds a continuous threshold transmission:

```text
A: f_next = .95 f + epsilon_f;                 l_next = .50 l + epsilon_l
B: f_next = .95 f + .20 l + epsilon_f;         l_next = .50 l + epsilon_l
C: f_next = .95 f + .20 l + .30(l−1)_+ + epsilon_f;
   l_next = .50 l + epsilon_l
```

These are supplied mechanisms, not discovered economics or market-calibrated parameters. Observations remain spread in bp and two informative stress proxies in proxy units. Rank two and four observed weeks of context are supplied. B has an exact stationary Gaussian initial law; C uses the existing 400 process-only burn-in transitions to approximate its non-Gaussian stationary law. Coupling and the hinge also change stationary distributions, so cross-world differences cannot be attributed solely to a transition coefficient.

**Mathematical deductions from [EXP-008](exp-008.md) and [EXP-009](exp-009.md).** B's triangular matrix retains the same eigenvalues as A while changing cross responses and stationary covariance. A matching learned spectrum alone cannot establish learned transmission. The linear-Gaussian population predictive-rank argument remains available in B; it is not guaranteed in C. In C, stable liquidity drives a stable persistent fundamental coordinate through a Lipschitz forcing; the source note establishes a unique causal finite-second-moment stationary solution and bounds finite-burn initialization influence. The hinge induces a positive fundamental mean; the observation intercept is not C's stationary mean spread.

For a Gaussian future liquidity value X with mean mu and positive standard deviation sigma, the exact hinge expectation is `(mu−1) Phi((mu−1)/sigma) + sigma phi((mu−1)/sigma)`, with the deterministic hinge at sigma=0. Thus averaging future threshold crossings differs from iterating a noise-free trajectory. The exact world-specific stochastic conditional expectation given true current state is evaluation truth only; no feasible learner is given that state or this expectation as an input.

## 2. Experiments, decisions and retained findings

Each decision below is the experiment's own predeclared outcome on its initially fresh test, not a pooled ranking across different roots. The linked records remain authoritative for full native-channel, subset and validation scores, coefficients, costs and limitations.

### EXP-008 — Conditional dynamics survived one linear interaction

[Protocol/results](exp-008.md) · [Numerical record](exp-008-results.json)

Question: does the existing observation-only RRR/affine method remain useful after retraining in B, and can a separate supervised alignment approximate the stipulated interaction? **Both provisional gates passed.** Forecast feasibility required a stable learned transition and conditional spread RMSE no more than 1.25 times correct coupled Kalman at every horizon. Spectral radius was **0.949050**; h1/4/12 ratios were **1.023530 / 1.015135 / 1.113179**. At h12, recursive RMSE was **2.175482 bp** versus correct Kalman **1.954296 bp**.

The separate training-label-assisted alignment passed its invertibility/condition guard (condition number at most 100) and off-diagonal tolerances (each within .05 of its supplied value). Aligned liquidity-to-fundamental coefficient was **0.195914**, reverse coefficient **−0.000465**. This shows accessible approximate coordinates under supplied supervision, not unsupervised semantic recovery or causal identification. A finite-window encoding need not be an exact economic state or Markov process.

The descriptive h12 reduction versus deliberately misspecified original-world Kalman was **71.9113%**, paired interval **[70.9997%, 72.7712%]**. This compares retraining with structural mismatch, not equal-information model superiority. Correct coupled Kalman and raw supervised state probes remained stronger. Recursive realized h12 spread RMSE **49.029577 bp** slightly exceeded direct RRR **49.015390 bp**; conditional usefulness did not imply uniform noisy forecast improvement. Retraining in B is method reuse across structures, not transfer of an unchanged A fit.

### EXP-009 — Quadratic point recursion failed at the long horizon

[Protocol/results](exp-009.md) · [Numerical record](exp-009-results.json)

Question: in C, does a quadratic latent transition improve on affine recursion with the same learned encoder and predictive readout? **Primary acceptance failed.** It required at least 5% lower h12 conditional RMSE and h4 no more than 1.05 times affine, with finite forecasts. Quadratic h4 RMSE **3.048858 bp** improved on affine **3.382078 bp**, but h12 **6.468275 bp** was worse than affine **2.470120 bp**. The h12 ratio was **2.618608**; relative reduction **−161.8608%**, paired interval **[−169.0219%, −154.5241%]**.

All sampled rollouts were finite; the failure was predictive, not a recorded numerical explosion. The h4 benefit and h12 deterioration occurred in both true-liquidity subsets. Direct quadratic raw OLS reached h12 **3.560273 bp**, better than quadratic recursion but worse than affine; richer features were not a uniform winner. Good supervised state-probe performance did not ensure good nonlinear long-horizon propagation.

Iterating a nonlinear fitted mean while ignoring future distributional information is a plausible contributor. Representation/readout restrictions, polynomial approximation and estimation are competing explanations. Their effects were not isolated, and the result neither demonstrates neural necessity nor condemns every nonlinear transition. This original failure remains part of the conclusion.

### EXP-010 — Distribution propagation helped one frozen full-budget model

[Protocol/results](exp-010.md) · [Numerical record](exp-010-results.json)

Question: can Gaussian moment propagation partially correct the point-recursion problem, and separately improve on affine? **Both gates passed.** All **302** reproduced mean/reference scalar values matched EXP-009 exactly; one centered training encoded-residual covariance and Gaussian closure were added after freezing means. On its own fresh test, closure h12 conditional RMSE was **2.169382 bp**, versus point **6.454019 bp** and affine **2.459508 bp**. These are same-test comparisons; the point score is not EXP-009's score on a different test.

The mechanistic criterion required at least 25% h12 improvement over point, the practical criterion at least 5% over affine, each with h4 ratio at most 1.05 and valid finite forecasts. Actual h12 reductions were **66.3871%** and **11.7961%**; h4 ratios **0.945604** and **0.858537**. The only interval, for closure versus point, was **[65.6333%, 67.1450%]**. No interval was computed for the practical affine contrast.

This supports the conditional usefulness of distribution propagation around this fixed nonlinear map under the chosen residual law. It is consistent with the plug-in concern, not proof of the true or sole cause of EXP-009's failure. Closure retained h12 conditional bias **+1.004259 bp**, nonzero held-out residual dependence and no h1 improvement. Realized h12 spread RMSE was **53.107184 bp** versus affine **53.115407 bp**; small noisy differences and validation ranking reversals do not establish population superiority or predictive-distribution calibration.

### EXP-011 — Point correction persisted, practical small-budget success did not

[Protocol/results](exp-011.md) · [Numerical record](exp-011-results.json)

Question: does the unchanged closure method beat same-budget affine in at least two of three twenty-history fits, with point correction a separate signal? **Primary practical signal failed, 0/3; separate mechanistic signal passed, 3/3.** Per-root gates used the same h12 improvement/h4 guard as EXP-010. All three practical h4 guards passed; none met the required h12 reduction.

| Training root | Closure h12 conditional RMSE bp | Affine h12 conditional RMSE bp | Same-root relative reduction |
| --- | ---: | ---: | ---: |
| 131 | 7.263534 | 7.332281 | +0.9376% |
| 132 | 5.350338 | 5.156413 | −3.7609% |
| 133 | 4.203115 | 4.396136 | +4.3907% |

Median paired h12 reduction was **0.9376%**, test-history interval **[−2.6893%, 3.2549%]**, including zero. The median is across same-root ratios, not a ratio of median errors. Point correction cannot rescue this practical failure or establish adequate absolute accuracy. Remaining biases, residual dependence and mixed subset comparisons persist. Root 132 even had slightly lower realized h12 error for closure (**54.017869** versus **54.040449 bp**) while its conditional error worsened.

The different full-budget EXP-010 and small-budget EXP-011 outcomes are descriptive context. Their training/test roots differ; this is not a paired retention experiment, a learning curve or a causal demonstration that scarcity removed the benefit. Affine remains a simple limited-data reference, without a universal data requirement or superiority claim.

### EXP-012 — Distribution discrimination did not establish reliable individual forecasts

[Protocol/results](exp-012.md) · [Numerical record](exp-012-results.json)

Question: can one frozen A-trained model's residual monitor detect B/C with low A false alerts, and separately rank inaccurate individual forecasts? The primary detection gate required A false-alert fraction at most 10% and B/C alert fractions each at least 50%, all finite. **Both residual detection and the marginal comparator criterion failed.** Residual alerts in A/B/C were **6.0457% / 12.5297% / 17.7900%**; marginal alerts **5.4247% / 22.2283% / 27.0320%**. Each passed A and failed both shifted-world requirements.

The residual score averaged twelve resolved native prediction-error quadratic forms using an **uncentered** training residual second moment. The marginal comparator used centered training observation covariance/mean at matching timestamps. Both thresholds were fixed from independent A calibration, with strict score greater than the pooled linear 95th percentile. No B/C calibration or adaptation occurred. Marginal world-discrimination AUROCs were higher descriptively than residual AUROCs in both comparisons, yet neither detector met the predeclared criterion. Stationary marginal shifts prevent attributing this discrimination specifically to changed dynamics.

Residual-score Spearman versus absolute conditional h12 error was **0.005247 / 0.121829 / 0.092451** within A/B/C. Unalerted B/C conditional RMSE remained **7.731635 / 11.269250 bp**. At the fixed calibration-median residual cutoff, C retained only **36.5297%** of origins with conditional RMSE **10.214668 bp**. These diagnostics do not certify retained forecasts as accurate or supply a selected rejection policy. Alert-group conditional and realized error orderings also reversed in some comparisons.

The sole independent-world bootstrap gave residual C-minus-A alert fraction **11.7443 percentage points**, interval **[8.0913, 15.3616] percentage points**, excluding zero. This positive distributional contrast does not rescue the failed sensitivity requirements or establish individual reliability, a temporal change alarm or identification of the changed law.

### EXP-013 — Closed-set likelihood weighting failed its practical gate

[Protocol/results](exp-013.md) · [Numerical record](exp-013-results.json)

Question: can three prescribed trained world candidates improve predictions through causal relative predictive likelihood? Each world supplied one observation-only candidate; A/B used affine recursion and C Gaussian closure. Each candidate fitted one **centered** native three-channel training residual covariance as a provisional zero-mean Gaussian scoring law. With equal priors, rolling weights normalized the exponentiated **sum** of twelve resolved one-step log scores. The same weights mixed forecasts at all horizons. No evaluation-world label entered weights; the separately labeled selection reference chose a trained candidate using that label only after ordinary forecasts existed.

**The practical gate failed.** Weighted h12 RMSE had to be at most .95 times both A-only and equal averaging in each of B/C, and at most 1.05 times A-only in A, with valid finite predictions everywhere.

| Evaluation world | A-only h12 bp | Equal h12 bp | Weighted h12 bp | Label-assisted selected h12 bp | Actual decision |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 3.089082 | 6.515766 | 4.750902 | 3.089082 | A preservation failed: 53.7966% degradation. |
| B | 7.908242 | 3.715171 | 3.990577 | 2.043857 | A-only comparison passed; equal comparison failed: 7.4130% deterioration. |
| C | 12.027165 | 6.701931 | 5.193146 | 2.035145 | Both comparisons passed: 56.8215% / 22.5127% reductions versus A-only / equal. |

Matching trained candidates had lower conditional error than weighting at every evaluated horizon/world, but the label-assisted selection reference is not an oracle true-state forecast or an available world classifier. B/C mean likelihood weights were hard to separate; B argmax recognition was **42.4292%**, C **54.2466%**. Entropy's association with weighted absolute conditional h12 error was **0.276476 / −0.214389 / 0.213970** in A/B/C, without a uniform individual-reliability interpretation.

The sole bootstrap's equal-world mean B/C h12 relative reduction versus equal averaging was **7.5498%**, interval **[5.2193%, 9.8886%]**, excluding zero. A positive average cannot rescue the failed B comparison or A preservation. The set contains trained examples of every evaluated world; model classes and training distributions differ. Correct-world training advantage and a possible mismatch between one-step likelihood and long-horizon mean-error objectives limit interpretation; neither was isolated as a cause of failure. Overlapping evidence and approximate scoring laws prevent interpreting these weights as calibrated structural posterior probabilities or evidence about unseen laws.

## 3. What the mathematics clarifies, and what the experiments do not identify

**Representation versus economic state.** Observation-only predictive compression can expose information useful for dynamics. Separate supervised probes and coordinate alignment measure accessibility to supplied labels. They do not identify economic axes without supervision, show all information is linearly accessible, establish Markov sufficiency or identify causal shocks. Rank sufficiency in a stipulated linear Gaussian setting cannot simply be carried into the threshold world.

**Mean dynamics versus innovation propagation.** For an affine map, expectation propagation depends only on the mean. For a nonlinear map, generally `E[g(Z)] != g(E[Z])`. For the frozen quadratic component `g_i(z)=b_i+a_i^T z+z^T B_i z`, symmetric B_i with half the cross-monomial coefficient on each off-diagonal, Gaussian input with mean m and covariance P gives:

```text
E[g_i(Z)] = g_i(m) + tr(B_i P)
J_i = a_i + 2 B_i m
Cov(g_i(Z)+U_i, g_j(Z)+U_j)
    = J_i^T P J_j + 2 tr(B_i P B_j P) + V_ij
```

Here independent zero-mean Gaussian U has covariance V. These first two output moments are exact for Gaussian input: odd centered Gaussian moments vanish and fourth-moment contractions supply the quadratic term. Quadratic output is generally non-Gaussian; replacing it by a Gaussian at the next step is **approximate repeated closure**. The quadratic expectation identity itself only needs finite second moments, but propagating covariance without higher moments needs the stipulated Gaussian approximation. This does not make closure an exact simulator forecast, Bayesian filter or true-state posterior.

The shared readout predicts the **next** observation, so horizon h uses h−1 transitions then that readout once. Initial encoded covariance P0=0 conditions on an observed encoding; it does not mean the economic state is known. The centered latent residual covariance describes an approximate encoded process, not identified physical process noise, fitted-parameter uncertainty or unknown-law uncertainty. With zero innovation covariance the closure reduces to point recursion; with no quadratic terms the affine mean is unaffected by covariance. The positive EXP-010 result validates a bounded conditional prediction comparison, not Gaussianity, temporal independence, homoskedasticity, conditional/joint calibration or the true cause of an earlier failure. Finite rollouts do not establish global polynomial stability.

**Conditional targets versus realized forecasts.** Conditional errors compare feasible observation-only forecasts to exact expectation given hidden current state, incorporating imperfect inference as well as approximation/estimation. Realized errors additionally contain future innovation and measurement noise. Lower conditional error need not give lower sample realized error, as EXP-009 and EXP-011 illustrate. The Phase I linear independent-noise decomposition must not be read as an exact sample-RMSE identity or assumed unchanged in the nonlinear world. Correct known Kalman in B is information-advantaged; the known coupled Kalman used in C is deliberately misspecified, not a correct nonlinear lower bound. Supervised probes and label-assisted selection also have distinct supplied information; none is equivalent to a feasible unknown-world predictor.

**Structural mismatch versus model selection and reliability.** EXP-012 tested a frozen A predictor and A-calibrated alarms against separate stationary worlds. EXP-013 compared candidates already trained on those worlds using approximate local predictive scores. Neither simulated a within-history regime transition, established calibrated probability of an individual error, learned structural posteriors or identified a changed economic law. Changes in stationary marginals confound dynamics attribution. The positive descriptive bootstrap contrasts in both experiments answer different questions from their failed gates. Statistical evidence that a fixed contrast is positive under test-history resampling is not success on a different practical criterion.

## 4. Samples, causal timing and uncertainty conventions

Every history has 100 retained observations. All validation/calibration and test entries below have 75 histories per listed world/root. Training-only preprocessing and ordinary fits remain separate from held-out histories. Validation did not select configurations; EXP-012 instead used its independent A sample for the specified calibration.

| Experiment | World / independent training roots and history budget | Validation or calibration roots | Initially fresh test roots, all now inspected |
| --- | --- | --- | --- |
| EXP-008 | B: 121, 350 histories | B122 | B123 |
| EXP-009 | C: 125, 350 histories | C126 | C127 |
| EXP-010 | C: 125, 350 histories, reproduction of EXP-009 mean parameters | C126 reused | C129 |
| EXP-011 | C: 131/132/133, 20 histories each, fits exclusive to each sample | C126 reused | C134, one common test across all three fits |
| EXP-012 | A: 136, 350 histories | A137 calibration only | A138 / B139 / C140 |
| EXP-013 | A142 / B143 / C144, 350 histories each | A145 / B146 / C147 | A148 / B149 / C150 |

EXP-008–011 use four-week windows ending at t=3..87 inclusive: 85 origins/history, 6,375 origins/evaluation split. Adjacent latent transition/residual pairs use t=3..86 to t+1, 84/history, never crossing histories. EXP-012–013 forecast at t=15..87: 73 origins/history, 5,475 origins/world. Their twelve residuals use predictors k=t−12..t−1 and resolved outcomes through y_t, without y_(t+1); the marginal EXP-012 comparator uses matching y_(t−11)..y_t timestamps. Training native residual moments/covariances use k=3..87, a different range from the resolved evaluation residuals. Horizons remain h1/4/12, without future assimilation. Hidden states supply exact evaluation truth and, only where prescribed, separate supervised diagnostic probes; they enter no ordinary prediction or detector.

All reported intervals used 2,000 whole-history draws with replacement, retaining all dependent origins, pooled RMSE before ratios and linear 2.5/97.5 percentiles. The alert-fraction contrast uses fractions rather than RMSE. No independent-origin uncertainty or cross-experiment paired inference is justified.

| Experiment / bootstrap root | Prescribed contrast | Resampling / origins retained |
| --- | --- | --- |
| EXP-008 / 124 | h12 recursive versus misspecified Phase I known Kalman relative RMSE reduction | Same 75 test histories for both methods; 85 origins. |
| EXP-009 / 128 | h12 quadratic point versus affine relative RMSE reduction | Same 75 test histories for both methods; 85 origins. |
| EXP-010 / 130 | h12 closure versus point relative RMSE reduction | Same 75 test histories for both methods; 85 origins. No practical-affine interval. |
| EXP-011 / 135 | Median of three same-root h12 closure-versus-affine relative reductions | Same 75 history indices across all methods/training roots; 85 origins; recompute median within each draw. |
| EXP-012 / 141 | Residual C alert fraction minus A false-alert fraction | Independent 75-history draws within C then A; 73 origins. Unrelated worlds are not paired. |
| EXP-013 / 151 | Equal-world mean of B/C h12 relative reductions weighted versus equal | Independent 75-history draws within B then C, paired methods within each world; 73 origins. Compute each world's reduction before averaging. |

These intervals describe test-history variation conditional on fixed fits/worlds, not training-population, parameter or model-class uncertainty. EXP-012 also excludes calibration-sample uncertainty. EXP-011's three-root ranges are descriptive, not intervals or an ensemble. EXP-009 versus EXP-010 uses different tests even though mean parameters match; EXP-010 versus EXP-011 also changes training samples/budget. Neither cross-experiment comparison is paired. All listed fresh test roots are inspected; historical records must not be reused as new blind confirmation. This synthesis generated no histories, predictions, scores or bootstrap draws.

## 5. Phase II conclusion and unresolved questions

**The best-supported bounded reference remains affine recursive RRR as a simple baseline under limited data. Gaussian moment closure is a useful conditional extension in the studied full-budget nonlinear configuration, not a universal winner.** Raw-window OLS, direct readouts and correctly specified known references remain necessary context; Phase I's direct residual second moments remain a simple uncertainty comparator in its original world. No experiment here selects a deployment model or demonstrates market/portfolio performance.

Phase II adds evidence of conditional mean usefulness after linear interaction retraining and of a specific nonlinear propagation correction. It retains the nonlinear point-recursion failure, small-budget practical failure, failed stationary mismatch-detection sensitivity and failed closed-set weighting gate. Innovation uncertainty can matter for nonlinear conditional means; that does not solve structural uncertainty or certify individual reliability. The practical failures survive positive descriptive contrasts and diagnostic passes.

Still missing are evidence of unsupervised economic meaning, reliable state/dynamics inference beyond supplied rank and informative proxies, unknown-law and parameter uncertainty, conditional/joint distribution calibration, individual-error reliability, unseen-law generalization, temporal regime-change behavior, defensible interventions and real-market validity. Questions about representation sufficiency, estimated dynamics, residual assumptions and matching the prediction objective to the decision remain open; no new experimental design or work is authorized here. Independent simulated histories are also a limited proxy for scarce calendar-time market data.

The separate [deferred JEPA question, Issue #37](https://github.com/mbzuaiciao/financial-world-model/issues/37), asks whether temporal prediction favors persistent over transient information. [EXP-002](exp-002.md) and [EXP-003](exp-003.md) motivate that hypothesis: the tested JEPA recipe lost linearly accessible liquidity accuracy, whereas predictive RRR compression could retain useful information. They do not isolate objective, target/EMA, architecture, optimization, regularization or probe-accessibility effects. Noncollapse is not economic sufficiency, and RRR's horizon control is not a JEPA intervention. Phase II closure is a natural opportunity for a **separately authorized review** of that question, with no obligation to pursue it or rescue JEPA. It remains independent of the Phase II failures; this document specifies no new objective, threshold, seed, experimental number or implementation protocol.

## 6. Documentation verification and source integrity — Issue #40

The six original experimental Markdown/JSON pairs, their recorded costs/provenance and all preceding experiments remain unchanged. This appendix adds interpretation of committed results; it does not replace the original protocols, expand their gates or establish proposed explanations as causes. The historical Phase I conclusion and verification record above remain intact. Only this appended synthesis, narrow README/milestone status and AGENTS current boundary are changed.

Static verification against committed base `6d2762799ad0753b5f68ba1cb76da0e4bcb06317` checked **89 explicitly sourced numerical claims** against full-precision EXP-008–013 JSON, including percentage transformations and rounding, and accounted for **105 printed decimal occurrences** including gate/world constants. It checked **82 protocol fields**, stored gate decisions and scalar ratio/point-contrast identities, split budgets/roots, inspected status, covariance/expectation/readout conventions and the six bootstrap designs. Methodological and mathematical review used the original source notes and read-only inspection of existing fitting, simulation, closure, monitor, weighting and runner source. No experimental code was imported or executed. The audit checked **90 local-link occurrences** across the four changed documents, including the new heading anchors.

Byte comparison confirmed **92 prior tracked files unchanged**, including **all 26 original experiment Markdown/JSON files** (the twelve Phase II records included), source/tests/simulators, checkpoints/artifacts, frontend and dependency/lockfiles. The complete **38,209-byte Phase I synthesis** remains the exact prefix of this document, SHA256 `f6240daa279bf28e8845f9bdf536a9f917cc876acea52c036b73892c5f75adfc`. Focused diff review confirmed only the four authorized documentation files changed; `git diff --check` passed.

No material numerical or gate discrepancy was found among the summarized claims. One known, pre-existing README setup inconsistency remains outside the narrow status edits: it calls NumPy the only runtime dependency and PyTorch deferred, while its existing EXP-002 section and `pyproject.toml` include PyTorch. The Phase I proposal language and earlier experiment verification claims remain historical; the new appendix/status text clarifies their timing rather than rewriting them. No original result was altered to reconcile the narrative.

Verification is static consistency review, not replication or an independent validation of simulator/model assumptions. It checks the new synthesis and status changes, while preserving rather than re-auditing every historical Phase I numerical claim or every value in the original records. It adds no bootstrap inference, confidence claim, deployment selection or causal explanation. **No simulation, scientific evaluation, refit, dependency installation, test suite, frontend build, desktop/mobile visual or accessibility check was performed for Issue #40**, as prescribed. No new architecture, research issue or Issue #37 implementation was started. Stop after the focused PR and reported commit; any future research requires separate authorization.

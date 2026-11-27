# Research synthesis — EXP-001 through EXP-003

## Research motivation

Can a machine learn a compact, economically useful model of an uncertain financial world from limited observations, when its underlying mechanisms are not known in advance? The aim is not to forecast every realized price or to assume that a model is the truth. It is to learn a defensible approximation of state and dynamics, quantify what remains uncertain, and eventually reason about conditional portfolio outcomes. Economic inductive biases may help when data are scarce, but their value must be tested rather than assumed. Finance is our testbed; JEPA is one candidate methodology, not the research objective.

The first three experiments establish a progression from statistical inference to predictive representation learning and a simpler mathematical control. They do not yet establish a learned, recursively evolving probabilistic world model.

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

## 6. Synthesis: evidence, deductions and hypotheses

| Status | Conclusion |
| --- | --- |
| Mathematical deduction | Identical immediate spread widening can have different conditional paths; conditional mean prediction admits a rank-two factorization here. |
| Experimental evidence | Simple statistical inference is effective; accurate conditional-response estimates coexist with much larger realized forecast errors. |
| Experimental evidence | The tested JEPA improves over random/PCA controls but repeatedly misses the liquidity-recovery threshold despite noncollapsed representations. |
| Experimental evidence | Matched-dimensional RRR preserves both state directions to near raw-probe accuracy; next-week RRR does not improve liquidity relative to four-week RRR. |
| Hypothesis | Predictive objectives may underweight economically important transient information in some settings; the mechanism of the JEPA deficit remains unresolved. |
| Open question | Can useful representations and coherent dynamics be learned with scarce observations, unknown structure and uncertainty about the model itself? |

The central distinction is between information that is predictable and information that is economically important. Liquidity can matter for immediate funding, liquidation and marked-to-market losses even if it dissipates quickly. That motivates examining state information directly, not merely latent prediction loss or long-horizon forecast RMSE. The existing experiments do not demonstrate the effect of such information on actual portfolio decisions.

A second lesson is methodological: choose the simplest model that answers the question. In a world deliberately specified as linear Gaussian, linear methods have a structural advantage. This does not establish that real financial systems are linear, or that neural representations are dispensable in richer environments.

## 7. What remains missing and the next research direction

We have useful static mappings from causal histories into compact coordinates and separate forecast readouts. The known Kalman filter has a coherent transition, but its equations are supplied. Neither the RRR readouts at different horizons nor the JEPA representation-probe evaluation establish a learned, recursively evolving latent state model.

A proposed small next step is to freeze a useful observation-only encoder and fit a shared affine latent transition and observation readout:

```text
z_(t+1) = F z_t + b + u_(t+1)
y_hat_t = D z_t + d
```

Learn from observable histories, then compare recursive mean rollouts with the direct forecast references across horizons; examine eigenvalues and stability of the learned transition as timescale diagnostics. A finite-window encoding need not be Markov, and residuals may be temporally correlated. Neither a fitted residual variance nor an eigenvalue match by itself establishes a valid stochastic world model. The true state directions are not identifiable from arbitrary latent rotations without additional assumptions or anchors. A later, separately approved experiment would define exact choices and stopping rules.

Other unresolved steps are uncertainty calibration (including structural uncertainty), economic interpretation and identifiability, learning curves under genuinely scarce training histories, robustness to changed dynamics/observability, and eventually real-market evidence. A separate bounded investigation of JEPA could test its specific failure mechanism; it is not required to proceed with alternatives. Portfolio risk and Metis integration remain contingent on evidence. This section is a proposal, not a new experiment protocol or an implemented capability.

## 8. Research boundaries and source records

All three experiments used independent histories, train root 101 (350 histories), validation 102 (75), and a separate initially fresh test root of 75 histories, each with 100 observations. Common causal origins are weeks 3–87 inclusive, with evaluation horizons 1, 4 and 12 weeks. Preprocessing and ordinary fitting use training observations only. Overlapping origins are dependent; paired intervals resample whole histories, and the three fixed neural seeds describe initialization/shuffle variation rather than sampling uncertainty. Test roots 103, 107 and 108 are now inspected; later reuse is benchmark evaluation, not a fresh confirmatory test. Use a new independent root for future confirmatory claims. No cross-root contrast above is presented as paired evidence.

The world is fixed, synthetic and uncalibrated; the latent dimension, informative proxies and stress semantics are supplied. Supervised evaluation-only state probes measure linearly accessible state information, not unsupervised semantic discovery. Relative-state discrimination is not causal attribution of shocks. No result establishes real-market validity, calibrated portfolio risk, investment performance, or the necessity of a given architecture. Data scarcity and structural shifts have not yet been tested.

This synthesis is a documentation-only interpretation of existing records. The original hypotheses, protocols, complete numerical outputs, negative findings and implementation checks remain authoritative: [EXP-001](exp-001.md) / [JSON](exp-001-results.json), [EXP-002](exp-002.md) / [JSON](exp-002-results.json), [EXP-003](exp-003.md) / [JSON](exp-003-results.json). See also the [research milestones](milestones.md). No new experiment was conducted for Issue #15.

# Gaussian geometry research synthesis — EXP-015–019

**Status: sequence concluded; no active experimental authorization.** The findings are mixed: classical mathematics was reproduced, a correct structural constraint sometimes helped, an incorrect constraint could hurt, and the adaptive estimator failed its joint retention/mitigation criterion. No model is selected for deployment. [Issue #54](https://github.com/mbzuaiciao/financial-world-model/issues/54) authorizes this documentation closure only; it is not EXP-020. [Phase I/II synthesis](research-synthesis.md), EXP-014 and independent [Issue #37](https://github.com/mbzuaiciao/financial-world-model/issues/37) remain unchanged and scientifically separate.

## Question and source record

The motivating question was whether knowledge of distribution geometry and dynamical structure helps **learn financial distribution dynamics**. Here “financial” means illustrative synthetic credit spreads, not observed markets. EXP-015/016 were educational verifications of established mathematics; EXP-017–019 tested bounded learning hypotheses. The one-step Riemannian Wasserstein paper was inspiration for the direction, not a method implemented or extended by this sequence. These exercises did not implement one-step Riemannian generation or a neural world model.

Each walkthrough and its retained JSON was read for this synthesis. Quantitative statements below are rounded from those records; means, paired ratios and gates were checked by read-only recalculation, without invoking historical experiment scripts.

| Record | Walkthrough | Retained results | Authorization / implementation PR |
| --- | --- | --- | --- |
| EXP-015 | [Optimal transport](exp-015.md) | [JSON](exp-015-results.json) | [#44](https://github.com/mbzuaiciao/financial-world-model/issues/44) / [#45](https://github.com/mbzuaiciao/financial-world-model/pull/45) |
| EXP-016 | [OU gradient flow](exp-016.md) | [JSON](exp-016-results.json) | [#46](https://github.com/mbzuaiciao/financial-world-model/issues/46) / [#47](https://github.com/mbzuaiciao/financial-world-model/pull/47) |
| EXP-017 | [Shared contraction](exp-017.md) | [JSON](exp-017-results.json) | [#48](https://github.com/mbzuaiciao/financial-world-model/issues/48) / [#49](https://github.com/mbzuaiciao/financial-world-model/pull/49) |
| EXP-018 | [Misspecification](exp-018.md) | [JSON](exp-018-results.json) | [#50](https://github.com/mbzuaiciao/financial-world-model/issues/50) / [#51](https://github.com/mbzuaiciao/financial-world-model/pull/51) |
| EXP-019 | [Adaptive soft constraints](exp-019.md) | [JSON](exp-019-results.json) | [#52](https://github.com/mbzuaiciao/financial-world-model/issues/52) / [#53](https://github.com/mbzuaiciao/financial-world-model/pull/53) |

## From moving probability mass to a law of motion

Write a Gaussian spread law as N(m,s²), with mean m and positive standard deviation s in basis points (bp); variance v=s² is in bp². Time t is in weeks. Geometry describes distances between laws; a dynamical model additionally specifies how a law evolves in time.

### 1. Quantile coupling, Gaussian W₂ and the mixture distinction

Quadratic Wasserstein distance minimizes the expected squared movement over couplings with prescribed marginals: `W₂²(P,Q)=inf E[(X−Y)²]`. In one dimension the cheapest assignment preserves rank. Indeed, for a<b and c<d, crossed rather than ordered assignments add cost `2(b−a)(d−c)>0`. Matching equal quantiles therefore gives

```text
W₂²(P,Q) = ∫₀¹ [F_P⁻¹(u)−F_Q⁻¹(u)]² du.
```

For Gaussians, use one shared Z~N(0,1): X=m+sZ and Y=m_ref+s_ref Z. Expanding the square, E[Z]=0 and E[Z²]=1 imply

```text
W₂² = (m−m_ref)² + (s−s_ref)².
```

Thus W₂ is in bp and the Gaussian metric is Euclidean in **(m,s)**, not (m,v). EXP-015 used P₀=N(100,10²), P₁=N(150,20²). Equal percentiles give `T(x)=150+2(x−100)` and `W₂²=50²+10²=2600 bp²`. Moving each paired particle a fraction α of the way gives

```text
X_α=(1−α)X₀+αT(X₀) ~ N(100+50α,(10+10α)²),  0≤α≤1.
```

This is a prescribed constant-speed endpoint geodesic, not a learned temporal law. At α=1/2 its variance is 225 bp². A 50/50 mixture instead chooses an endpoint population for each entire observation: total variance is within-component variance `(100+400)/2=250` plus between-mean variance `25²=625`, giving **875 bp²**. Both means are 125 bp, but the laws differ; the mixture is not Gaussian. The interpolation fraction α has no assigned calendar-time dynamics.

### 2. OU paths, marginal diffusion and free-energy descent

EXP-016 supplied an Ornstein–Uhlenbeck SDE, rather than learning one:

```text
dX=κ(θ−X)dt+ηdB,
κ=0.5/week, θ=150 bp, η=20 bp/√week, X₀~N(100,10²).
```

The integrating factor for X−θ gives exponential drift decay; the independent Brownian integral has variance q(h). Hence the exact transition is

```text
X(t+h)=θ+(X(t)−θ)e^(−κh)+sqrt(q(h))Z,
q(h)=η²(1−e^(−2κh))/(2κ),  Z independent of the past.
```

Expectation gives `m'=κ(θ−m)`. Applying Itô's formula to X² and subtracting the derivative of m² gives `v'=η²−2κv`. Gaussian initial conditions remain Gaussian, with

```text
m(t)=150−50e^(−0.5t),
v(t)=400−300e^(−t),  s(t)=sqrt(v(t)).
```

The stationary law is π=N(150,400). Writing the evolving density as ρ, individual noise becomes density diffusion through the Fokker–Planck equation, with D=η²/2=200 bp²/week:

```text
∂ₜρ=∂ₓ[κ(x−θ)ρ]+D∂ₓₓρ.
```

Its equivalent Wasserstein gradient flow uses free energy `F(ρ)=D KL(ρ||π)`, up to a constant. KL is dimensionless because it integrates `ρ log(ρ/π)`; F has units bp²/week. Expanding log π gives quadratic potential energy plus the entropy term `D∫ρ log(ρℓ)dx`, where fixed reference length ℓ makes the logarithm dimensionless. Variation of entropy contributes the diffusion term explicitly:

```text
δF/δρ=D[log(ρ/π)+1],
∂ₓ(δF/δρ)=D(∂ₓρ)/ρ+κ(x−θ),
∂ₜρ=∂ₓ[ρ∂ₓ(δF/δρ)]=D∂ₓₓρ+∂ₓ[κ(x−θ)ρ].
```

On the Gaussian family this energy is `F(m,s)=κ[(m−θ)²+s²]/2−D log(s/s_ref)+constant`, where s_ref is a fixed positive reference scale in bp. The (m,s) metric makes its negative gradient

```text
m'=κ(θ−m),  s'=D/s−κs;
v'=2ss'=η²−2κv.
```

For calculations, `KL(N(m,s²)||π)=log(s_π/s)+[s²+(m−θ)²]/(2V)−1/2`, with V=400 bp² and s_π=20 bp, keeps every ratio dimensionless. This recovers the same marginal evolution through a different mathematical description.

Actual stochastic paths receive fresh innovations and may cross ranks. A monotone transport map between two marginals is a different coupling; it is not those paths' joint law. Likewise, OU relaxation approaches π asymptotically, whereas EXP-015's geodesic reaches its supplied endpoint at α=1. Sharing a limiting law does not make the paths or time parametrizations identical.

### 3. Learning finite-step contraction, then relaxing it

For a one-week step Δ, exact OU moments satisfy `m_next=a m+θ(1−a)` and `v_next=a²v+V(1−a²)`, where a=e^(−κΔ). The **shared relation a_v=a_m²** is therefore structural knowledge about this family. In fixed units u=m/20, w=v/400, fit

```text
u_next=a_m u+b,  w_next=a_v w+c,
b=mean(u_next−a_m u),
c=max(10⁻⁶,mean(w_next−a_v w)).
```

These intercepts minimize the equally weighted normalized mean/variance squared residuals at fixed slopes. Fitting uses mean/variance residuals; Gaussian W₂ uses mean/SD and is the evaluation metric. Independent affine fitting chooses a_m∈G and a_v∈G² separately, G={0.001,...,0.999}; hard fitting chooses one a∈G and enforces (a_m,a_v)=(a,a²). The hard family is a strict subset of this already restricted positive, contractive affine baseline. For a hard fit, matching exact OU moments recovers `κ_hat=−log(a)` per week, `θ_hat=20b/(1−a)` bp and `η_hat=sqrt(2κ_hat·400c/(1−a²))` bp/√week. These describe the fitted OU approximation, not necessarily the true process.

EXP-018 kept θ=150 and V=400 but used separate mean and centered-fluctuation rates: κ_m=0.5 in both worlds, κ_v=0.5 matched versus 0.15 misspecified. Then `m_h=θ+(m₀−θ)e^(−κ_m h)` and `v_h=V+(v₀−V)e^(−2κ_v h)`. The misspecified variance slope is e^(−0.3), not a_m²=e^(−1). This rejects only the common-κ family: the Gaussian energy `κ_m(m−θ)²/2+κ_v s²/2−κ_v V log(s/s_ref)` still generates the two moment equations by negative gradient. Changing κ_v also changes innovation variance `V(1−e^(−2κ_v))`, so sampling difficulty is not held constant.

EXP-019 added the dimensionless soft objective

```text
L_λ=(SSE_mean+SSE_variance)/n_train + λ(a_v−a_m²)²,
λ∈{0,0.01,0.1,1,10,hard}.
```

The intercept profiles are unchanged because the penalty does not contain b or c. Zero reproduces independent fitting; hard is exact equality, not a large finite penalty. Intermediate strengths allow unequal contractions and do not establish an exact original OU/free-energy model. Four fixed folds hold out ensemble indices i mod 4=j. Each candidate is scored by **unpenalized observable one-step** squared moment error, averaged over held-out ensembles; weakest λ wins exact ties. The selected strength is refitted on all n observations before test. This supplies no access to true parameters, world labels or long-horizon targets.

## What was observed, and what the gates mean

EXP-015 used 100,000 coupled source/map draws and an independent target sample of the same size, seed 20261211. EXP-016 compared analytic marginals, 100,000 exact-transition particle histories at 0.5-week steps, and Gaussian-gradient Euler integration at 0.01 weeks through week 8, seed 20261212. These were mathematical demonstrations, not learning comparisons.

EXP-017–019 each used ten paired replicates and fresh roots 20261213, 20261214 and 20261215 respectively, with separate train/test streams. Training exposed only empirical mean/population variance at weeks 0 and 1 of 128-particle ensembles; n=4 and n=16 budgets were nested. Initial training means/SDs lay in [110,140]/[12,18] bp. Tests used eight ensembles for each unseen (mean,SD) law (80,8),(80,28),(180,8),(180,28), giving 32 test ensembles per replicate. All fitted methods started from the same noisy test moments; true coefficients and underlying initial laws were evaluation-only. Persistence and a known-law oracle were controls; the latter had a parameter-information advantage but still used noisy observed initial moments. Analytic future references remove future target Monte Carlo noise, not initial-moment uncertainty. Horizons were 1,4,12 weeks.

For learning results, let I_i,H_i be independent/hard h12 mean W₂ across those 32 ensembles in replicate i, and `R_i=(I_i−H_i)/I_i`. EXP-018 uses `D_i=R_i,matched−R_i,misspecified`. A bar below denotes the arithmetic mean of ten replicate errors; it is not a median paired ratio. Historical studies have different roots and are **unpaired across experiments**; common-noise pairing applies within the specified study only.

| Record and scope | Exact predeclared criterion | Recorded outcome and boundary |
| --- | --- | --- |
| EXP-015: mathematical OT example | Algebraic rtol=atol=10⁻¹²; coupled and independent W₂ relative deviation ≤1% each; midpoint mean/SD errors ≤0.5 bp each | W₂=50.9902 bp analytic, 50.9681 coupled, 51.0702 independent sorted; midpoint variances 225 versus 875 bp². **14/14 checks passed**, not a forecasting result. |
| EXP-016: supplied OU/gradient-flow equivalence | Algebraic rtol=atol=10⁻¹²; particle mean/SD errors ≤0.5 bp at every reported time; numerical mean/SD errors ≤0.2 bp and W₂ to exact ≤0.3 bp; finite values, positive SD and full-grid KL nonincrease with absolute tolerance 10⁻¹² | Exact equations agree; maximum **reported-time** numerical Gaussian W₂ discrepancy 0.0482 bp. **49/49 checks passed**. No dynamics were learned. |
| EXP-017: matched, n=4, h12 | median paired R_i≥10% **and** ≥7/10 strict hard wins | **Passed:** median R=40.03%, 8/10 wins; arithmetic mean error I→H **6.4807→4.7005 bp**. Two substantial negative trials remain. |
| EXP-018: paired two-world sensitivity, n=16, h12 | median D_i≥0.10 (10 percentage points) **and** D_i>0 in ≥7/10 replicates | **Passed:** median D=142.99 percentage points, 7/10 positive. D was negative in trials 1,4,7. Passing sensitivity is not by itself evidence of harm. |
| EXP-019: adaptive A, h12, joint target | Matched n=4: Ā≤1.10H̄ **and** Ā≤0.90Ī; misspecified n=16: Ā≤1.10Ī **and** Ā≤0.90H̄; **all four required** | **Joint NO-GO:** both matched comparisons failed; both misspecified mitigation comparisons passed. Successful implementation validation did not rescue the scientific gate. |

EXP-016 reported times were 0,0.5,1,2,4,8 weeks; KL checks covered both full 801-point grids, not just those times. Zero denominators invalidate the corresponding percentage gates: any required paired ratio in EXP-017/018, or reference aggregate in EXP-019. None occurred in these saved primary comparisons. The thresholds are provisional decision rules, not statistical-significance tests.

### Retained positives, reversals and adaptive failure

- **EXP-017:** n=16 descriptive arithmetic means were **3.1925→2.8161 bp** (I→H), without a second gate. In primary n=4 trials 0 and 1, hard errors increased by **67.64% and 96.11%** versus independent. The positive median does not establish consistent advantage.
- **EXP-018:** fresh matched n=16 median R was **−4.10%**, with **5/10** hard wins, despite arithmetic means 2.3054→2.1646 bp. Matched n=4 retained a descriptive aggregate benefit, **8.5067→4.2986 bp**. In the misspecified primary cell, arithmetic mean error increased **2.1643→4.6945 bp (+116.91%)**, with only **2/10** hard wins. That is actual descriptive harm in addition to diminished relative advantage. Small baseline errors amplify relative losses; negative/mixed D values were not discarded. This fresh paired comparison does not reuse EXP-017's inspected root.
- **EXP-019:** expected endpoint ordering held in both primary aggregates, but adaptation still failed the joint target. The following errors are arithmetic means in bp; percentages use ratios of those means, not median paired improvements.

| EXP-019 primary cell | Independent Ī | Hard H̄ | Adaptive Ā | Versus independent | Versus hard |
| --- | ---: | ---: | ---: | --- | --- |
| Matched n=4 | 9.2062 | 6.9614 | 8.5237 | 7.41% better; required ≥10%: **fail** | 22.44% worse; allowed ≤10%: **fail** |
| Misspecified n=16 | 2.9012 | 5.4602 | 3.1565 | 8.80% worse; allowed ≤10%: **pass** | 42.19% better; required ≥10%: **pass** |

Adaptive had **0/10 strict wins against hard in matched n=4**, and **0/10 against independent in misspecified n=16**: its respective target endpoints were never strictly beaten in individual trials. Against the other endpoints, it won 6/10 matched trials versus independent and 7/10 misspecified trials versus hard. Misspecified n=16 selected **zero penalty in 8/10** trials; the other two selected 0.01 and worsened h12 error versus independent. Mitigation therefore largely came from reverting to the flexible endpoint, not establishing a uniformly better adaptive solution. EXP-019 passed **1,003 implementation checks** while its scientific joint gate failed; numerical validation and research success answer different questions.

## Decision, limitations and learning questions

The bounded conclusion is mixed. Matched structural regularization can help with limited data, but advantage is not consistent across trials, budgets and fresh roots. Incorrect structure can induce bias. Choosing its strength from scarce noisy one-step snapshots did **not** meet the joint long-horizon retention/mitigation target. One-step CV does not optimize h12 W₂, especially when n=4 leaves three training ensembles per fold. Changed innovation noise in the two-rate world also limits attribution to structural mismatch alone.

Both constrained and independent models share strong scalar-Gaussian, affine, time-homogeneous, positive-contraction assumptions and fixed grids. Synthetic Gaussian support can include negative spreads. Known-law oracles have information unavailable to learners. Neither passed gates nor mathematical consistency prove novel theory, universality, causality, real-market validity, learned neural world models, calibrated trading utility or one-step Riemannian generation. No model was selected for deployment; the independent JEPA question was not settled. No historical experiment, extra seed, fitting procedure or scientific result is added by this synthesis.

The remaining learning questions are **undecided and unauthorized**. A self-study progression is to consolidate quantile transport and Wasserstein geometry, then entropy/free-energy gradient flows and the distinction between path couplings and marginal laws. After that, the open decision is whether a genuinely distinct task with real observations, or non-Gaussian/multivariate geometry, warrants research at all. This is not an implementation proposal, EXP-020 reservation, literature-review requirement, new issue or permission to run anything. Any future research requires separate explicit authorization.

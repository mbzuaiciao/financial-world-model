# A synthetic credit world, from first principles

## Research record — Issue #3

- **Hypothesis:** distinct latent economic mechanisms can produce the same contemporaneous credit spread change but different subsequent dynamics.
- **Scope:** specify a weekly linear Gaussian world and explain it through a static Learn page. No simulator, dataset, estimation, training, or empirical results.
- **Metrics:** independently verified equations, matrix ranks, half-lives, and worked spread/P&L examples; passing Python tests and frontend build; responsive and keyboard inspection where available.
- **Stopping rule:** complete the specification, teaching page, required checks, and review submission. Do not start the next research milestone.
- **Results:** algebra below establishes the stated hypothesis within the assumed model. This is a mathematical illustration, not experimental evidence. Actual software validation is recorded in the PR.
- **Limitations:** parameters are illustrative and provisional, not empirically inferred. Gaussian spread levels can be negative. This is a local stylized model, not a market-calibrated generator or causal model of real markets.

## 1. Economic intuition and notation

A credit spread is the extra yield demanded for credit exposure relative to a reference rate. A basis point (bp) is 0.01 percentage point: 100 bp is 1 percentage point. We use a single stylized spread, not a term structure or a security-pricing model.

A spread can widen because credit fundamentals deteriorate, or because trading becomes temporarily difficult. The same widening need not imply the same future path. Here these interpretations are assumptions encoded in two hidden variables, not findings about actual markets.

Time $t = 0,1,2,\ldots$ counts **weeks**. A state is a compact description of the system at a time. Let the column vector $q_t=(f_t,l_t)^{\mathsf{T}}$ contain dimensionless fundamental credit stress $f_t$ and liquidity stress $l_t$. Positive values mean more stress; negative values mean less stress relative to normal. “Normalized” means each component has stationary mean zero and variance one under the distribution specified below. It does not mean clipping to [0, 1], nor normalization fitted to observations.

## 2. How a state evolves

An AR(1) equation says next week's state retains a fraction of this week's state and receives a fresh surprise:

$$
\begin{aligned}
f_{t+1} &= 0.95 f_t + \varepsilon^f_{t+1} \\
l_{t+1} &= 0.50 l_t + \varepsilon^l_{t+1} \\
q_{t+1} &= A q_t + \varepsilon_{t+1} \\
A &= \begin{bmatrix} 0.95 & 0 \\ 0 & 0.50 \end{bmatrix}
\end{aligned}
$$

A is the **transition matrix**: its rows tell us how today's components contribute to next week's components. Zero off-diagonal entries mean no cross-state transmission in this model. The coefficients 0.95 and 0.50 are dimensionless weekly persistence, not annual rates. An **innovation** $\varepsilon$ is new process uncertainty, not measurement error.

Choose independent zero-mean Gaussian innovations:

$$
\begin{aligned}
\varepsilon_{t+1} &\sim \mathcal{N}(0,Q) \\
Q &= \mathrm{diag}(0.0975,0.75)
= \mathrm{diag}(1-0.95^2,1-0.50^2) \\
\text{Innovation SDs: } &\sqrt{0.0975} \approx 0.312250;\quad
\sqrt{0.75} \approx 0.866025 \quad \text{(state units)} \\
q_0 &\sim \mathcal{N}(0,I_2)
\quad \text{independently of all subsequent innovations}
\end{aligned}
$$

All innovations are independent across weeks and components. For a scalar component $x$ with persistence $\rho$, stationarity requires $V=\rho^2 V+\sigma^2$. Thus $V=\sigma^2/(1-\rho^2)=1$ with the chosen variances. Starting from $\mathcal{N}(0,I_2)$ makes the joint process stationary, with independent components. These noise choices preserve the chosen normalization; they do not express measured financial volatility.

**Conditional expectation** is an average over the randomness still unknown after specifying information. Given an exact state $q_t$, the next innovation averages to zero, so $\mathbb{E}[q_{t+1}\mid q_t]=Aq_t$. This is different from knowing $q_t$ from noisy market observations.

## 3. What an observer sees

Observe $y_t=(s_t,x_t,b_t)^{\mathsf{T}}$ once per week, including at $t=0$:

$$
\begin{aligned}
y_t &= c + Hq_t + \eta_t \\
c &= (100,0,0)^{\mathsf{T}} \\
H &= \begin{bmatrix}30&30\\1&0.2\\0.2&1\end{bmatrix} \\
s_t &= 100 + 30 f_t + 30 l_t + \eta^s_t \quad \text{(bp)} \\
x_t &= f_t + 0.2 l_t + \eta^x_t \quad \text{(standardized proxy units)} \\
b_t &= 0.2 f_t + l_t + \eta^b_t \quad \text{(standardized proxy units)} \\
\eta_t &\sim \mathcal{N}(0,R),
\quad R=\mathrm{diag}(9,0.0625,0.0625)
\end{aligned}
$$

H is the **observation matrix**: each row says how sensitive one measurement is to the hidden components. Its first row has units bp per state unit; the other rows have proxy units per state unit. The intercept c sets the normal spread at 100 bp and the proxy reference levels at zero. x is an equity-stress proxy; b is a bid-ask-stress proxy. Neither is an equity return or an actual quoted bid-ask spread. “Standardized proxy” is a unit convention, not a claim that each noisy proxy has total variance one.

Measurement-noise SDs are **3 bp, 0.25 proxy units, and 0.25 proxy units** respectively. Measurement errors are independent across weeks and indicators, and independent of $q_0$ and all process innovations. Conditional on $q_t$, the three measurement errors are independent; the observations themselves generally share state-driven dependence. All numerical loadings and noise levels are provisional illustrations.

Timing for a future implementation: draw $q_0$, observe $y_0$, then for each week draw $\varepsilon_{t+1}$, update $q_{t+1}$, and draw $\eta_{t+1}$ to observe $y_{t+1}$. Independent simulation histories must use independent random streams; later issues must predeclare split seeds and any preprocessing. Hidden states remain evaluation-only unless an oracle baseline is explicitly labeled.

## 4. Equal widening, different persistence

For this illustration **replace the random initial state** with one of two fixed scenarios. Start from a pre-shock reference $q=(0,0)$ with mean spread 100 bp, then set $q_0=(1,0)$ (fundamental shock) or $q_0=(0,1)$ (liquidity shock). A “unit shock” means a one-state-unit displacement, not a one-innovation-SD event or a random draw conditioned on a probability-zero event.

Iterating the transition gives:

$$
\begin{aligned}
q_h &= A^h q_0 + \sum_{j=1}^{h} A^{h-j}\varepsilon_j \\
\mathbb{E}[q_h\mid\text{scenario}] &= A^h q_0 \\
\mathbb{E}[s_h\mid\text{scenario}] &= 100+30\rho^h \\
\rho &= 0.95\ \text{(fundamental)}\quad\text{or}\quad 0.50\ \text{(liquidity)}
\end{aligned}
$$

The sum is empty at $h=0$. Future zero-mean innovations and measurement errors vanish in expectation; they are not assumed absent from the stochastic model. A deterministic display uses zero errors to show these mean paths. Both scenarios therefore have an **initial mean spread of 130 bp**, a 30 bp widening. An actual noisy observation need not equal 130 bp. Mean initial proxies differ: $(x_0,b_0)=(1,0.2)$ versus $(0.2,1)$.

The half-life is the time for the **excess spread above 100 bp** to halve. Solve $\rho^h=1/2$: take logs to get $h\log\rho=\log(1/2)$, hence $h_{1/2}=\log(0.5)/\log(\rho)$. It is about **13.513407 weeks** for fundamentals and **1 week** for liquidity. The first is a real-valued interpolation; weekly samples first fall to half or below at week 14. Half-life is not the time for the total spread level to halve.

| Weeks h | Fundamental mean spread (bp) | Liquidity mean spread (bp) | Fundamental P&L vs. baseline (<span>$</span>) | Liquidity P&L vs. baseline (<span>$</span>) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 130.000000 | 130.000000 | −1,500,000.00 | −1,500,000.00 |
| 1 | 128.500000 | 115.000000 | −1,425,000.00 | −750,000.00 |
| 4 | 124.435188 | 101.875000 | −1,221,759.38 | −93,750.00 |
| 12 | 116.210803 | 100.007324 | −810,540.13 | −366.21 |

Compute P&L from unrounded spreads; displayed values are rounded independently, with ties rounded away from zero. These are analytical conditional means, not simulated outcomes or forecasts fitted to data.

## 5. Can the hidden mechanisms be distinguished?

**Instantaneous information.** Rank counts independent state directions visible through a linear map. H has rank 2: the two proxy rows form a 2×2 minor with determinant $1\times1-0.2\times0.2=0.96\ne0$. With noiseless measurements and known H, a single full observation distinguishes both components.

**Information across time.** For two states, stack the observation map and its one-week evolution:

$$
\begin{aligned}
O &= \begin{bmatrix}H\\HA\end{bmatrix} \quad (6\times 2) \\
HA &= \begin{bmatrix} 28.5&15\\0.95&0.1\\0.19&0.5\end{bmatrix} \\
\mathrm{rank}(O) &= 2 \quad \text{(it already contains rank-2 H)}
\end{aligned}
$$

With **spread alone**, $H_s=[30,30]$ has rank 1. One spread value cannot separate f and l: any states with the same sum produce the same noiseless spread. But:

$$
\begin{aligned}
O_s &= \begin{bmatrix}H_s\\H_s A\end{bmatrix}
= \begin{bmatrix}30&30\\28.5&15\end{bmatrix} \\
\det(O_s) &= 30\times15 - 30\times28.5 = -405\ne0 \\
\mathrm{rank}(O_s) &= 2
\end{aligned}
$$

To see why, let $z_0=(s_0-100)/30$ and $z_1=(s_1-100)/30$ in the noiseless, innovation-free case. Then $z_0=f_0+l_0$ and $z_1=0.95f_0+0.50l_0$. Subtract $0.50z_0$ to obtain $f_0=(z_1-0.50z_0)/0.45$; recover $l_0=z_0-f_0$. Distinct persistence creates information over time. If persistence were equal, these two spread-only rows would be proportional and rank would fall to 1.

This **observability** test concerns a known deterministic linear system. It does not guarantee exact recovery from finite noisy histories with unknown innovations. Even with known parameters, measurement and process uncertainty remain; a filter estimates a distribution over states. Nor does observability prove that unknown parameters are identifiable from finite data. Similarity changes of latent coordinates can leave observation dynamics unchanged: for invertible T, $q'=Tq$ gives $A'=TAT^{-1}$ and $H'=HT^{-1}$ (with transformed state/noise covariances). Arbitrary learned latent coordinates need not map one-to-one to named economic mechanisms. Evaluation must make any alignment/probe method explicit and avoid fitting it to held-out test labels.

For the standard observability criterion see [Harvard's linear system theory notes](https://hankyang.seas.harvard.edu/OptimalControlEstimation/app-lti-system-theory.html). The ranks and recovery equations above are derived specifically for our chosen matrices.

## 6. What the paths mean for a portfolio

Consider a duration-hedged long-credit position: hedge reference-rate duration in the illustration while retaining credit spread exposure. Define **CS01 = <span>$</span>50,000 per bp as a positive dollar loss per bp widening**. This is our explicit magnitude/sign convention; conventions elsewhere can differ. It is a fixed first-order sensitivity, not a full pricing model.

$$
\begin{aligned}
\Pi_h &= -\mathrm{CS01}\times(s_h-100) \\
\mathbb{E}[\Pi_h\mid\text{scenario}] &= -1{,}500{,}000\times\rho^h \quad \text{dollars} \\
\Delta\Pi_h &= \Pi_h-\Pi_{h-1}
= -\mathrm{CS01}\times(s_h-s_{h-1}),\quad h\ge1
\end{aligned}
$$

Π is cumulative mark-to-market P&L **relative to the pre-shock baseline**, not the portfolio's total value or this week's change. Both scenarios begin with a <span>$</span>1.5m loss. From week 0 to week 1, expected incremental P&L is +<span>$</span>75,000 for the fundamental scenario and +<span>$</span>750,000 for liquidity. Those gains reduce the initial loss; they are not positive cumulative profits. The table reports cumulative levels, not increments.

The [CME credit risk management explanation](https://www.cmegroup.com/articles/2024/using-bloomberg-credit-futures-in-credit-portfolio-risk-management.html) describes spread sensitivity and separating reference-rate exposure. Our sign convention and dollar size are stipulated here. We omit carry, default, convexity, hedge basis, and subsequent random shocks from the deterministic illustration. A real duration hedge does not remove all risk. These paths are not risk limits, calibrated loss distributions, or trading advice.

## 7. What remains unknown, and what learning might add

- **Noisy observations:** y is an imperfect measurement; the true q is not supplied to ordinary predictors.
- **Future innovations:** even exact knowledge of today's state would not reveal next week's surprises. Mean paths are not confidence bands or guaranteed recovery paths.
- **Unknown structure:** the real world may violate our transition, linearity, Gaussianity, independence, or fixed-parameter assumptions. Parameter estimation adds uncertainty too.

The specified dynamics are known by construction to a future **simulator**. A **Kalman filter with known A, H, Q, R, c and initial distribution** would be a structural-information reference: it sees noisy observations, not hidden-state inputs, and estimates states under correct-model assumptions. It has more parameter knowledge than fitted baselines. A hidden-state oracle would be a separate, explicitly labeled reference. **Fitted statistical baselines** must estimate their allowed parameters on training histories; **JEPA** would learn predictive representations from observable histories and remains only a candidate. None is implemented here.

Future evaluation should distinguish state/mechanism understanding (evaluation-only hidden-state recovery, stress discrimination, and conditional response fidelity) from complementary forecast error. Neither forecasting superiority nor low latent prediction loss alone establishes understanding. Exact thresholds, split seeds, alignment/probe procedures and other evaluation methods must be predeclared in future issues; no experiments are designed or run here. Scenarios are imposed displacements in this specified simulator, not evidence of causal effects in real markets.

## Verification

The companion `tests/test_foundations.py` independently uses decimal repeated multiplication for paths, exact rational matrix arithmetic for ranks and stationary variances, and logarithmic half-life checks. The note derives the same quantities algebraically. It is an arithmetic check, not a simulator or model implementation. It also checks the numerical literals shown in the note and Learn page to catch transcription drift. No new dependency is needed.

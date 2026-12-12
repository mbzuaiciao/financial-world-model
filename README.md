# Financial World Model

A minimal research workspace for learning financial market dynamics and reasoning about portfolio risk under uncertainty. **Simulator and education:** the Python package generates reproducible synthetic credit histories and deterministic stress scenarios; the static Astro frontend includes an overview, Learn lesson, and interactive Explore page backed by a committed educational export. Persistence, fitted affine OLS, and known-parameter Kalman filtering are implemented for EXP-001. EXP-002 adds one fixed two-dimensional temporal JEPA-style candidate with matched random and PCA controls. No portfolio risk engine is implemented.

**Start here for the scientific findings:** [Research synthesis — Phase I and Phase II](docs/research-synthesis.md). **Both phases are concluded.** The appended [Phase II synthesis — EXP-008 through EXP-013](docs/research-synthesis.md#phase-ii-research-synthesis--exp-008-through-exp-013) preserves the original Phase I text and all experimental records. It distinguishes bounded nonlinear-propagation gains from failed scarce-data, reliability and weighting gates. The project remains open scientifically; there is no active experimental authorization.

**Gaussian geometry sequence concluded:** [EXP-015–019 synthesis and learning guide](docs/geometry-research-synthesis.md) consolidates the mathematical derivations, mixed findings and adaptive joint NO-GO. No model is selected for deployment and no experimental authorization is active. Future research requires separate explicit authorization.

**Phase II bounded result:** [EXP-008 — liquidity-to-fundamental transmission](docs/exp-008.md) retrains the same RRR/affine method in one directed linear world. Both provisional forecast and separate label-assisted alignment gates passed; raw probes and correct Kalman remain better, and realized forecasts do not uniformly improve. Phase I records are preserved.

**EXP-009 result:** [Threshold transmission and quadratic latent dynamics](docs/exp-009.md) preserves one RRR encoder/readout while adding quadratic transition features. The primary gate failed: h4 conditional error improved, but h12 worsened to 2.619× affine despite finite rollouts. Severe-stress and direct quadratic OLS comparisons remain documented; no retuning.

**EXP-010 result:** [Gaussian moment propagation through frozen quadratic dynamics](docs/exp-010.md) reproduced EXP-009 parameters exactly, then added one encoded innovation covariance. Both separate gates passed: h12 conditional error fell 66.39% versus point recursion and 11.80% versus affine. Residual dependence, remaining bias and approximation limits are retained; no mean-model changes or tuning.

**EXP-011 result:** [Twenty-history Gaussian moment propagation](docs/exp-011.md) failed the primary practical affine comparison (0/3 roots), while the separate point-correction diagnostic passed (3/3). Median h12 improvement versus affine was 0.94%, paired 95% interval [−2.69%, 3.25%], including zero. Absolute errors, remaining biases and mixed subset findings are retained; root 134 is inspected.

**EXP-012 result:** [Causal reliability monitoring](docs/exp-012.md) froze one A-trained model and independent A-calibrated thresholds. Primary detection failed: residual alerts were 6.05%/12.53%/17.79% in A/B/C, missing both shifted-world 50% requirements; the marginal comparator also failed. Individual-error associations were weak and retained errors remained large. The positive C-minus-A alert contrast does not rescue those failures; roots 138/139/140 are inspected.

**EXP-013 result:** [Competing predictive world models](docs/exp-013.md) failed the practical gate: likelihood-weighted h12 error degraded 53.80% versus A-only in A and worsened 7.41% versus equal averaging in B. C passed both improvement criteria. The descriptive equal-world B/C reduction 7.55% (95% interval [5.22%, 9.89%]) does not rescue either failure. Weights are predictive-likelihood weights, without posterior calibration or unseen-law identification; roots 148/149/150 are inspected. Issue #37 remains deferred.

## Research question

Can representations of market history distinguish persistent fundamental stress from transient liquidity stress and capture their conditional dynamics? Forecast error against simple baselines is complementary evidence; forecasting superiority or low latent loss alone does not establish mechanism understanding.

We start with a **synthetic credit market**. A simulator specifies the data-generating process and gives us controlled observations and hidden states for evaluation. A **learned world model** must infer useful dynamics from observable histories; it is not the simulator and does not get access to its hidden states. JEPA (Joint Embedding Predictive Architecture) is one candidate method, not a commitment or a demonstrated solution.

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node.js with npm. Use **Python 3.12** (supported on macOS ARM; selected by `.python-version`), **Node.js 22.23.4+**, and **npm 9.6.5+**. Python is constrained to the 3.12 series to keep the initial environment narrow. uv can download a compatible interpreter if needed. No GPU or paid services are required.

From the repository root:

```sh
uv sync
uv run pytest
```

uv installs the minimal `src/financial_world_model` package and development test dependency into `.venv`. NumPy is the only runtime dependency; PyTorch and other unused libraries are deliberately deferred. Commit `uv.lock` when dependencies change. For subsequent reproducible installs, use `uv sync --locked`.

Frontend (in a separate terminal, from the repository root):

```sh
cd frontend
npm ci
npm run dev
```

Open the printed local URL (normally `http://localhost:4321`). To build and inspect the static output:

```sh
cd frontend
npm ci
npm run build
npm run preview
```

Both frontend command blocks start at the repository root. `npm run build` writes `frontend/dist/`; no application backend, database, or deployment is configured. Astro uses strict TypeScript configuration; the build compiles the page but is not a standalone TypeScript type check. The lockfile pins the resolved npm dependency graph.

## Generate and verify the synthetic world

See [simulator usage, fixed verification, and seed recipe](docs/simulator.md) and the [measured verification record](docs/simulator-verification.json). From the repository root:

```sh
uv sync --locked
uv run pytest
uv run python scripts/verify_simulator.py
```

The diagnostic uses root 104 with 2,000 independent histories of 100 observations, never future test data. It reports all predeclared checks and returns a nonzero exit code on failure. The committed run passed all 18 checks; negative spreads occurred in 0.924% of observations and were not clipped. These are implementation sanity checks, not evidence of real-market validity.

```python
from financial_world_model.simulator import generate_histories, deterministic_scenarios

sample = generate_histories(350, 100, seed=101)
observations = sample.observations  # (350, 100, 3), future model inputs
# sample.evaluation_only_states is (350, 100, 2); evaluation/oracle use only.
scenarios = deterministic_scenarios()  # fundamental, liquidity; weeks 0..12
```

The predeclared 500-history dataset recipe is train/validation/test = 350/75/75 with separate roots 101/102/103. Generate each independently on demand; no bulk dataset is committed. T=100 includes week 0, so histories have weeks 0..99. Observable columns are spread (bp), equity-stress proxy, and bid-ask-stress proxy (standardized proxy units). Hidden components are dimensionless fundamental and liquidity stress. Future ordinary models receive only observations. No normalization or windowing is performed.

## Explore the educational data

Open `/explore` after starting the frontend. Compare zero-noise shocks, adjust their common magnitude, inspect a fixed-CS01 P&L illustration, or select one of five noisy histories. Hidden simulator states are concealed by default and may be explicitly revealed as **educational ground truth**, not learner inputs.

```sh
uv run python scripts/export_explore.py
uv run python scripts/export_explore.py --check
```

The committed `frontend/src/data/explore.json` contains only educational root **105**, five histories × 100 observations, plus two deterministic 13-point unit-shock paths from the existing Python simulator. Research roots 101–103 and diagnostic root 104 are never exported. No simulator runs in TypeScript: scenario controls only scale the exported excess spread around its fixed 100 bp intercept. See [Explore provenance and limitations](docs/explore.md) for shapes, units, IDs, defaults, verification, and the illustrative portfolio calculation. No backend, chart library, or new dependency is required.

## EXP-001 statistical references

See [the frozen EXP-001 protocol and Kalman derivation](docs/exp-001.md). It separates state inference, supervised diagnostic probes, relative-state discrimination, conditional dynamics, and noisy observation forecasting. Four causal observations and common origins/horizons keep available history controlled. OLS fitting/scaling uses training data only; the Kalman filter knows simulator parameters but receives no hidden-state inputs.

```sh
uv sync --locked
uv run pytest
# Run once, after committing implementation/protocol with a clean working tree:
uv run python scripts/run_baselines.py
```

The runner records validation before test and refuses to overwrite `docs/exp-001-results.json`. Once EXP-001 evaluates root 103, later use is a reused benchmark, not a fresh blind test. No tuning is permitted against its results. Statistical usefulness thresholds are provisional outcomes; negative results must be retained. No new runtime dependencies are needed. The recorded test run reduced 12-week spread RMSE from 50.2379 to 38.5314 bp (23.30%; paired 95% interval [22.09%, 24.51%]). Kalman state RMSEs were 0.1901/0.1955 with balanced accuracy 0.9867 on the prescribed subset. Both provisional signals passed; incomplete recovery and finite-sample method reversals remain documented in the note. Root 103 is now **inspected**.

## EXP-002 compact representations

See [the fixed EXP-002 protocol and JEPA derivation](docs/exp-002.md). Representation training uses **only training observations**; frozen forecast readouts and supervised evaluation-only state probes are fitted afterward. Exactly three prescribed seeds are compared with matched initial encoders, two-component PCA, and unchanged statistical references. Compact state/dynamics usefulness is the primary question; forecasting superiority is complementary.

```sh
uv sync --locked
uv run pytest
# Once, after committing implementation/protocol with a clean working tree:
uv run python scripts/run_jepa.py
```

Fresh test root **107** is held until validation is reported; inspected root 103 is not generated/scored by EXP-002. The runner retains progress/failure and refuses existing results/artifacts, preventing silent additional runs. `docs/exp-002-results.json` records every fixed seed/control, collapse diagnostic, loss/cost, median/range, and decision. Tiny NPZ checkpoints retain matched initial/final encoders, not bulk data. PyTorch is the only added direct dependency. The fixed run completed: compact usefulness **failed (0/3 seeds)** due to liquidity-state error, while the separate descriptive learning-benefit thresholds against random/PCA passed. Median trained 12-week conditional RMSE was 3.2486 bp versus PCA 5.9814 and matched-random median 12.9868; this does not override the failed primary signal or establish a need for JEPA. Root **107 is now inspected**. No search, extra runs or test-driven tuning occurred.

## EXP-003 predictive compression control

[EXP-003](docs/exp-003.md) freezes two NumPy rank-two reduced-rank regressions (four-week primary and one-week secondary targets), compares the existing frozen JEPA checkpoints without retraining, and uses fresh test root 108 with paired whole-history bootstrap. Run `uv run python scripts/run_reduced_rank.py` only once after committing the protocol; existing results prevent overwriting. The single run passed the four-week primary signal: liquidity RMSE 0.200396 versus median frozen JEPA 0.330160 (39.30% reduction; paired 95% interval [37.58%,41.48%]). Both RRRs passed usefulness; one-week did not improve liquidity, and RRR remained slightly worse than the raw state probe. All three unchanged JEPA encoders retained their liquidity deficit on the same fresh histories. Root **108 is now inspected**. This shows predictive-compression feasibility in this world, without isolating the source of the JEPA deficit.

## EXP-004 recursive affine mean dynamics

[EXP-004](docs/exp-004.md) reuses the frozen four-week RRR encoder and learns one affine transition and one next-observation readout from observations alone. The single run on fresh root **110 (now inspected)** passed the provisional feasibility gate: spectral radius 0.949544; recursive/direct conditional spread RMSE ratios 0.998976/0.995602 at 4/12 weeks. Learned half-lives were 13.388/0.993 weeks. Residual temporal dependence and growing latent-window errors remain documented; realized forecasts do not uniformly improve. This supports conditional-mean feasibility in this fixed world, not a probabilistic generative model, Markov sufficiency or economic identification. The guarded runner `uv run python scripts/run_latent_dynamics.py` refuses the existing record.

## EXP-005 sample efficiency

[EXP-005](docs/exp-005.md) relearns every scaler, four-week RRR encoder, dynamics/readout and evaluation probe independently for nested 5/20/50/350-history budgets across roots 112/113/114. The single common fresh-test run on **115 (now inspected)** failed the primary N=20 retention gate (0/3 roots). The separate median 12-week conditional RMSE reduction against same-budget raw OLS passed: 18.97%, paired test-history 95% interval [15.67%,22.17%]. One root favored raw OLS; small-budget liquidity recovery and nonmonotonic curves remain documented. Stable approximate eigenvalues did not ensure retained accuracy. This provides limited synthetic method-pair evidence, not real-market data requirements. The runner `uv run python scripts/run_sample_efficiency.py` refuses the existing record.

## EXP-006 observation-only Gaussian state-space estimation

[EXP-006](docs/exp-006.md) fits three deterministic linear Gaussian models at the same 20-history budget, using Kalman filtering, training-only RTS smoothing and exactly 30 EM updates. The single common fresh-test run on **117 (now inspected)** failed the primary mean signal (0/3): one-week conditional error was worse than recursive RRR, median relative reduction −19.90%, paired 95% interval [−22.54%,−17.43%]. The separate marginal 90% interval coverage criterion passed 3/3, but intervals were wider and NLL worse than raw-OLS Gaussian references. Likelihood improved slightly; stability/coverage did not establish better conditional fidelity. Full derivations, traces, state/dynamics diagnostics and negative findings are retained. `uv run python scripts/run_state_space.py` refuses the existing record.

## EXP-007 stochastic residual covariance

[EXP-007](docs/exp-007.md) keeps the recursive RRR means unchanged and propagates one paired latent-innovation/spread-residual covariance analytically, including cross-horizon dependence. The single common fresh-test run on **119 (now inspected)** passed provisional feasibility (3/3 roots). Same-mean direct residual covariance nevertheless had slightly better h12 marginal NLL at every root: median propagated excess +0.000314 nats, paired 95% interval [+0.000208,+0.000395]. Mixed cumulative-path covariance errors and nonzero residual dependence remain documented. This is bounded uncertainty feasibility, not better means, covariance superiority or joint calibration. `uv run python scripts/run_stochastic_residuals.py` refuses the existing record.

## Research roadmap

The [canonical mathematical note](docs/mathematical-foundations.md) specifies the weekly synthetic world and analytical examples. **Phase I is complete:** EXP-001–007 cover statistical inference, compact representations, shared affine dynamics, nested-budget sample efficiency, jointly fitted Gaussian models and fixed-mean stochastic residuals. The failed JEPA compact-usefulness, N20 retention and EM mean signals remain part of that conclusion; passing marginal uncertainty criteria do not establish joint calibration or real-market validity.

The [Phase II synthesis](docs/research-synthesis.md#phase-ii-research-synthesis--exp-008-through-exp-013) concludes the interacting/nonlinear dynamics, innovation propagation, limited-data and structural-reliability work. Affine recursive RRR remains a simple limited-data reference; Gaussian closure helped the studied nonlinear full-budget configuration, without universal superiority. Structural reliability and candidate weighting remain unresolved after their failed gates. No model is selected for deployment. [Issue #37](https://github.com/mbzuaiciao/financial-world-model/issues/37) remains an independent JEPA question. Separately authorized [EXP-014 / Issue #42](docs/exp-014.md) completed one immediate-target contrast: the primary gate failed (1/3 seeds), despite 12.61% median paired liquidity improvement (descriptive 95% interval 9.50%–15.47%). This does not prove persistence bias or settle Issue #37. See [milestones and remaining questions](docs/milestones.md).

The substantive **Learn** and educational **Explore** pages are linked from the overview. World Model and Experiments remain planned, with no placeholder routes or fabricated learned results.

## Research limitations and working rules

Synthetic experiments test behavior under assumptions we choose. They do not establish real-market validity, causal identification, trading performance, calibrated risk estimates, or investment advice. EXP-001 evaluates only synthetic statistical references; it provides no real-market validation. Preserve negative and inconclusive findings and distinguish oracle information from observable inputs.

Follow [AGENTS.md](AGENTS.md). Each research issue records its hypothesis, scope, metrics, stopping rule, results, and limitations. Issue #40 concluded documentation-only Phase II closure. Issue #42 authorized [EXP-014](docs/exp-014.md), now completed: three fixed immediate-target JEPA runs, one common test152 evaluation and the prescribed bootstrap153, preserving previous implementations, records and synthesis. Root152 is inspected; no further experimental authorization is active. Stop after results, verification and one focused PR regardless of outcome. Issue #37 remains independent; no tuning or follow-on research is authorized. Future research needs separate explicit authorization. No license has been selected; the owner must decide before one is added.

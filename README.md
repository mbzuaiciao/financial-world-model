# Financial World Model

A minimal research workspace for learning financial market dynamics and reasoning about portfolio risk under uncertainty. **Simulator and education:** the Python package generates reproducible synthetic credit histories and deterministic stress scenarios; the static Astro frontend includes an overview and Learn lesson. No statistical baseline, learned model, interactive Explore page, or portfolio risk engine is implemented.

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

## Research roadmap

The [canonical mathematical note](docs/mathematical-foundations.md) specifies the weekly synthetic world and independently checked analytical examples. Run the frontend and open `/learn` for the accessible lesson. This is mathematical exposition, not empirical validation. The simulator below is **implemented**; statistical baselines, learning, and their evaluation remain **planned**. See [proposed milestones](docs/milestones.md) for hypotheses, metrics, stopping rules, and limitations.

1. **Implemented:** synthetic credit market with persistent fundamental stress and transient liquidity stress, independent seeded histories, and separate deterministic conditional-mean scenarios.
2. Statistical baselines: simple persistence and linear predictors, plus a Kalman filter; label any hidden-state oracle separately.
3. Minimal JEPA: test whether learning predictive representations offers measurable benefit over those baselines.
4. Evaluation: examine evaluation-only hidden-state recovery, stress discrimination, and conditional response fidelity alongside forecast error, robustness, and failure cases. Use frozen training-only preprocessing. Future issues must predeclare exact thresholds, split seeds, and evaluation methods, including any alignment/probe procedures; no experiments are designed here.
5. Eventually: uncertainty and scenario reasoning for portfolio risk; consider Metis integration only after useful evidence exists.

The substantive **Learn** page is available and linked from the overview. Explore, World Model, and Experiments remain planned, with no placeholder routes or fabricated results. Later work may consume experiment JSON as static data.

## Research limitations and working rules

Synthetic experiments test behavior under assumptions we choose. They do not establish real-market validity, causal identification, trading performance, calibrated risk estimates, or investment advice. No method has been evaluated here. Preserve negative and inconclusive findings and distinguish oracle information from observable inputs.

Follow [AGENTS.md](AGENTS.md). Each research issue records its hypothesis, scope, metrics, stopping rule, results, and limitations. Issue #5 stops at the simulator, deterministic scenarios, and predeclared verification, after tests and review submission. Statistical baselines, JEPA, interactive frontend functionality, portfolio risk machinery, and experiment infrastructure remain outside this scope. No license has been selected; the owner must decide before one is added.

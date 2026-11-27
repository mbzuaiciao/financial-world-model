# Financial World Model

A minimal research workspace for learning financial market dynamics and reasoning about portfolio risk under uncertainty. **Initialization only:** the Python package is importable and the Astro landing page is static. There are no simulated markets, trained models, experiments, or risk estimates yet.

## Research question

Can a learned representation of market history distinguish persistent fundamental stress from transient liquidity stress, and improve held-out prediction over simple statistical baselines?

We will start with a **synthetic credit market**. A simulator specifies the data-generating process and gives us controlled observations and hidden states for evaluation. A **learned world model** must infer useful dynamics from observable histories; it is not the simulator and does not get access to its hidden states. JEPA (Joint Embedding Predictive Architecture) is one candidate method, not a commitment or a demonstrated solution.

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node.js with npm. Use **Python 3.12** (supported on macOS ARM; selected by `.python-version`), **Node.js 22.23.4+**, and **npm 9.6.5+**. Python is constrained to the 3.12 series to keep the initial environment narrow. uv can download a compatible interpreter if needed. No GPU or paid services are required.

From the repository root:

```sh
uv sync
uv run pytest
```

uv installs the minimal `src/financial_world_model` package and development test dependency into `.venv`. Runtime dependencies are empty; PyTorch and other unused libraries are deliberately deferred. Commit `uv.lock` when dependencies change. For subsequent reproducible installs, use `uv sync --locked`.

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

## Proposed roadmap

All research milestones below are **planned**. See [proposed milestones](docs/milestones.md) for hypotheses, metrics, stopping rules, and limitations.

1. Synthetic credit market: persistent fundamental stress and transient liquidity stress, with independent simulation histories for each data split.
2. Statistical baselines: simple persistence and linear predictors, plus a Kalman filter; label any hidden-state oracle separately.
3. Minimal JEPA: test whether learning predictive representations offers measurable benefit over those baselines.
4. Evaluation: compare held-out predictions, stress discrimination, robustness, and failure cases using frozen training-only preprocessing.
5. Eventually: uncertainty and scenario reasoning for portfolio risk; consider Metis integration only after useful evidence exists.

Future frontend sections are Learn, Explore, World Model, and Experiments. This issue provides their descriptions only, with no placeholder routes or fabricated results. Later work may consume experiment JSON as static data.

## Research limitations and working rules

Synthetic experiments test behavior under assumptions we choose. They do not establish real-market validity, causal identification, trading performance, calibrated risk estimates, or investment advice. No method has been evaluated here. Preserve negative and inconclusive findings and distinguish oracle information from observable inputs.

Follow [AGENTS.md](AGENTS.md). Each research issue records its hypothesis, scope, metrics, stopping rule, results, and limitations. Initialization ends after environment checks and static frontend verification; implementing simulation, models, baselines, or experiment machinery is outside Issue #1. No license has been selected; the owner must decide before one is added.

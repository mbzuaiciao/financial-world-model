# Synthetic credit simulator — Issue #5

## Research record

- **Hypothesis:** the implementation reproduces the stipulated stationary linear Gaussian dynamics and distinct conditional responses to equal fundamental and liquidity shocks.
- **Scope:** a seeded NumPy history generator, a separate zero-noise scenario helper, deterministic/structural tests, and a fixed-seed implementation diagnostic. Local CPU only.
- **Metrics:** the predeclared checks below, with actual values in [the verification record](simulator-verification.json). No performance claims about learned models.
- **Stopping rule:** report reproducibility and the fixed checks, investigate implementation errors if needed, and open a PR. Do not alter seeds, parameters, or thresholds to improve outcomes. Stop and disclose any unresolved failure.
- **Results:** all 18 diagnostic checks passed on the first run; 21 tests passed, including existing arithmetic checks. Negative observed spreads: 0.924%, left unclipped. See the committed JSON for every measured value. No seeds, parameters, or thresholds were changed; no failed checks occurred. Do not treat these sanity checks as statistical inference.
- **Limitations:** stipulated mechanisms, uncalibrated Gaussian parameters, possible negative spreads, no real-market validity or causal claim. No baselines, JEPA, interactive UI, preprocessing, portfolio engine, or experiment platform.

## Model and API

The [canonical mathematical specification](mathematical-foundations.md) is unchanged. All parameters are fixed in `src/financial_world_model/simulator.py`: A = diag(0.95, 0.50), Q = diag(0.0975, 0.75), c = (100, 0, 0), H rows (30, 30), (1, 0.2), (0.2, 1), and R = diag(9, 0.0625, 0.0625). No parameters are fitted or tuned.

```python
from financial_world_model.simulator import generate_histories, deterministic_scenarios

histories = generate_histories(350, 100, seed=101)
observations = histories.observations  # (350, 100, 3): future model inputs
evaluation_only_states = histories.evaluation_only_states  # (350, 100, 2)
scenarios = deterministic_scenarios()  # (2, 13, 3) observations, weeks 0..12
```

Arrays are float64. Observation order is `(spread, equity_stress_proxy, bid_ask_stress_proxy)` with units `(bp, standardized proxy units, standardized proxy units)`. Hidden order is `(fundamental_stress, liquidity_stress)`, both dimensionless. The two arrays have separate storage and explicit names, but this is a convention, not enforced security. Future ordinary models must receive **only `.observations`**; hidden states are reserved for evaluation or explicitly labeled oracle references. The two proxies are not actual returns or quoted bid-ask spreads; their total variances need not equal one.

`T` counts observations **including t=0**. For T=100, weeks are 0..99, with 99 transitions. Each history starts with q0 ~ N(0,I), then observes y0. At each subsequent week, draw the transition innovation, update the state, then draw measurement noise and observe. There is no burn-in because the stipulated initial distribution is stationary. Gaussian draws are independent in the model; no spread clipping is applied.

Each call creates `SeedSequence(seed).spawn(N)` in history-index order and a local `Generator(PCG64(child))` for each child. Draw order per history is q0 (2 standard normals), observation error at t=0 (3), then alternating transition (2) and observation (3) draws. Extending N or T preserves existing history/time prefixes. Repeating a root repeats histories; do not reuse a root across splits. The global NumPy RNG is untouched. [NumPy's spawning documentation](https://numpy.org/doc/stable/reference/random/parallel.html) describes the high-probability stream separation; it is not a proof of probabilistic independence for deterministic pseudorandom numbers.

`deterministic_scenarios()` has no RNG and is separate from stationary data. Index order is `SCENARIO_NAMES = ("fundamental", "liquidity")`, with q0=(1,0) and (0,1), respectively. It returns 13 observations for weeks 0..12, with both process and observation noise zero, using the same A, H and c. These are analytical mean paths, not stochastic samples or portfolio valuations.

## Predeclared future dataset recipe

Generate on demand, with independent spawned histories within each separate seed root. Do not concatenate histories before splitting or connect their time axes.

| Split | Independent histories | Observations per history | Seed root |
| --- | ---: | ---: | ---: |
| Train | 350 | 100 | 101 |
| Validation | 75 | 100 | 102 |
| Test | 75 | 100 | 103 |
| Diagnostic only (not a training split) | 2,000 | 100 | 104 |

Train/validation/test total 500 histories. Call `generate_histories` separately for each row. Tests check only shapes, finiteness, and exact same-seed reproducibility for the future splits, including test; they do not inspect split moments or tune on them. No bulk data, loader, normalization, windows, or training pipeline is committed. Any later preprocessing must be fitted only on training observations.

## Fixed verification procedure

The following choices are recorded before executing the diagnostic. No command-line seed, sample-size, parameter, or tolerance overrides are provided.

- All stochastic checks use **2,000 histories × 100 observations, root 104 only**.
- Pool all 200,000 states for means, variances, and cross-state Pearson correlation. Use population-style sample variance/SD (`ddof=0`); these are descriptive diagnostics, not unbiasedness or inference claims.
- For lag-one Pearson correlations, first form pairs `(q[i,t], q[i,t+1])` within each history, then pool the 198,000 pairs and center each pooled vector separately. Never create boundary pairs across histories.
- Each hidden mean: absolute deviation from 0 ≤ 0.06 state units. Each hidden variance: absolute deviation from 1 ≤ 0.10. Absolute cross-state correlation ≤ 0.06. Each lag-one correlation: absolute deviation from 0.95 / 0.50 ≤ 0.03.
- Observation residuals are `y − c − Hq`, pooled over all observations, using an independent literal copy of the canonical parameters for verification. For each indicator, absolute sample mean ≤ 0.05 × specified SD; sample SD within 5% of 3, 0.25, 0.25 respectively.
- Transition residuals are `q_next − A q_current` using within-history pairs only. Apply the same normalized mean and SD tolerances against √0.0975 and √0.75.
- Compare deterministic spread paths at weeks 0, 1, 4, 12 against `100 + 30 ρ^h`, absolute tolerance 1e-9 bp. Unit tests also use independent decimal repeated multiplication, retaining unrounded values (the canonical note's displayed six decimals are rounded, not 1e-9 reference values).
- Report the diagnostic fraction of observed spreads below zero; **no positivity gate**. Always report all checks and return exit code 1 if any fails. These checks are sanity checks, not formal statistical inference or financial validation.

From the repository root:

```sh
uv sync --locked
uv run pytest
uv run python scripts/verify_simulator.py --output docs/simulator-verification.json
```

The command prints the full JSON and optionally writes it. Omit `--output` to verify without overwriting the committed record. Read `all_passed` and each check's actual value, target, tolerance, units, and result. Failures must remain reported; do not edit the record to conceal them. The JSON records Python, NumPy, machine, RNG, and statistical conventions. Dependency resolution is pinned in `uv.lock`. NumPy is the only added dependency; no GPU is required.

The recorded run used macOS ARM, Python 3.12.11, NumPy 2.5.5, pytest 8.4.2, and uv 0.13.10. Dependency resolution used `uv add numpy` before `uv sync --locked`. In the restricted workspace, uv commands were prefixed with `UV_CACHE_DIR=/private/tmp/fwm-uv-cache` to select a writable cache; this does not change simulation seeds or parameters. All 21 tests and 18 diagnostic checks passed on the first run, including exact split reproducibility, zero-noise paths, and independent arithmetic tests. Frontend changes only correct implementation-status text; `npm ci` and `npm run build` passed with unchanged frontend dependencies. No simulator UI was added.

Exact repeated arrays are verified in the recorded environment. Bit-for-bit equality across different NumPy builds, releases, or machines is not promised by [NumPy's compatibility policy](https://numpy.org/doc/stable/reference/random/compatibility.html). Preserve the lockfile and draw order for reproducibility. Mechanism understanding remains the research goal; future learned-model evaluation and complementary forecast error are outside this issue.

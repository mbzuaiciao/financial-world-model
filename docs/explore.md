# Educational Explore page — Issue #7

The `/explore` page consumes a committed Python export, not a browser simulator. It illustrates why equal current spread widening can conceal different stipulated dynamics. This is a pedagogical hypothesis, not a user study or learned-model result. See [the milestone record](milestones.md) for scope, metrics, and stopping rule.

## Provenance and reproducibility

From the repository root, using the existing pinned Python 3.12 environment:

```sh
uv sync --locked
uv run python scripts/export_explore.py
uv run python scripts/export_explore.py --check
uv run pytest
cd frontend
npm ci
npm run build
npm run dev
```

Open the printed local URL at `/explore`. `--check` regenerates in memory and compares the exact serialized content without writing. The export has no seed/sample override; it calls only `generate_histories(5, 100, seed=105)` and `deterministic_scenarios()` from the existing module. No simulator parameter, API, draw order, or lockfile changes are needed. A `--check` mismatch in another environment should be investigated and disclosed, not silently overwritten.

`frontend/src/data/explore.json` records Python/NumPy versions, source module, RNG, purpose, root, history IDs, child spawn keys, shape, column order, units, weekly timing, scenario order, and the spread intercept. Float64 values are serialized without manual rounding. Only these arrays are exported:

| Content | Shape | Order / units |
| --- | --- | --- |
| Educational observations | 5 × 100 × 3 | spread (bp), equity stress proxy, bid-ask stress proxy (proxy units) |
| Educational ground-truth states | 5 × 100 × 2 | fundamental, liquidity (dimensionless state units) |
| Zero-noise unit-path observations | 2 × 13 × 3 | same observation order and units |
| Zero-noise unit-path states | 2 × 13 × 2 | same state order and units |

History IDs are `educational-105-001` through `educational-105-005`, with child spawn keys `[0]` through `[4]`. Histories include t=0 and have weeks 0–99. Scenario order is fundamental then liquidity, with weeks 0–12, no random seed, and unit displacements (1,0) and (0,1). Deterministic paths are not stationary stochastic samples.

**Root 105 is educational only.** It is separate from training/validation/test roots 101/102/103 and diagnostic root 104; none of those histories is exported or consulted for the page. Future ordinary learners must consume only observations. Revealing educational ground truth is an explicit teaching aid; research hidden states retain their evaluation/oracle restriction. The reveal toggle hides a display, not access to the bundled JSON. Export reproducibility is for the pinned environment, not a promise of identical floats across all NumPy builds or platforms.

## Controls and presentation choices

- Start with common magnitude 1 state unit, week 4, history 1, hidden states concealed, and numeric tables collapsed. Week 4 is an illustrative default chosen without a prescribed horizon, not optimized against a dataset.
- The native range is 0–2 in steps of 0.1. Scale **only exported excess spread**: `100 + magnitude × (unit_spread − 100)`. No AR recurrence or random draws run in TypeScript. At zero, both paths are flat at 100 bp; at one, they match the Python unit paths; at two, excess spread doubles.
- Scenario charts share a fixed 100–160 bp vertical scale. History panels use separate axes that adapt to each history and include zero. Labels and tables expose units and values; apparent heights across separate scales are not comparable.
- Spread, equity proxy, and bid-ask proxy have separate panels. Revealed fundamental/liquidity states have a separate, explicitly labeled panel and table. Proxies are not actual returns or bid-ask quotes. Negative Gaussian spreads are retained.
- The selected horizon spans weeks 0–12. The simple portfolio illustration uses fixed positive-loss CS01=$50,000/bp: `P&L = −50,000 × (spread − 100)` dollars. It shows initial and selected-horizon cumulative P&L plus the entire 13-week table. Reduced loss is a recovery, not positive cumulative profit; increments are differences between cumulative values.
- Reset restores all defaults and collapses tables. Native inputs support keyboard use; line styles distinguish the two scenario/state series in addition to color. SVG titles/descriptions and expandable numeric tables provide textual alternatives. The page has no animation and no chart library.
- History summaries/tables use three decimals; scenario spread tables use six, with currency rounded to cents from full-precision spreads. Standard `Intl.NumberFormat` display rounding is used. No calculation uses rounded display values. Zero-magnitude P&L displays $0.00, not negative zero.

## Verification and limitations

Focused Python tests compare every exported numeric value exactly against the existing simulator, verify metadata and shapes, intercept generator calls to require root 105 only, and check export regeneration without writes. Independent decimal analytical calculations check scaling at magnitudes 0, 1, 2 and weeks 0, 1, 4, 12 (1e-9 bp) and cumulative P&L (1e-6 dollars). Browser interaction checks must exercise the actual client presentation; Python export checks alone do not validate TypeScript.

Actual validation in Python 3.12.11 / NumPy 2.5.5 on macOS ARM:

- `uv sync --locked`: passed with unchanged lockfiles. A temporary writable uv cache was selected with `UV_CACHE_DIR=/private/tmp/fwm-uv-cache` in this restricted workspace.
- `uv run pytest`: 27 passed, including the prior arithmetic/simulator checks and six educational-export checks. Exact regeneration matched the committed JSON. No failures or adjustments to seeds, simulator parameters, or thresholds occurred.
- `npm ci` and `npm run build`: passed, three static routes. The temporary npm cache was `/private/tmp/fwm-npm-cache`. No dependency changes.
- In-app browser: the actual slider was exercised at 0, 1, and 2 and the horizon selector at 0, 1, 4, and 12. All 24 displayed scenario spreads and 24 cumulative P&L values agreed with analytical expectations within their six-decimal / cent rounding; zero magnitude displayed $0.00, unit initial loss −$1.5m, double initial loss −$3m.
- All five histories selected successfully. Each showed 100 observed rows; reveal populated 100 ground-truth rows and both 100-point state lines, while hide removed the hidden numeric displays. The first/last observed and hidden rows for all five histories (50 displayed values) were independently compared with Python and matched within three-decimal rounding.
- Reset restored magnitude 1, horizon 4, history 1, concealed states, and collapsed tables. Keyboard checks covered slider Home/End/arrows (including step 0.1), Tab to the horizon control, reset Enter, checkbox Space, disclosure Enter, skip-link focus/activation, and visible focus outlines.
- Desktop 1440px and mobile 390px charts/readability were inspected; document/table overflow was also checked at 320px with tables open. No horizontal overflow, missing local anchor target, or browser console error was found. Overview → Explore and Learn → Explore navigation worked. Chart titles/descriptions and numeric alternatives were inspected. Temporary preview stopped after checks.

Full screen-reader behavior, cross-browser/device coverage, and formal accessibility/usability testing remain untested. The Astro build compiles TypeScript but is not a separate type check. The stop condition is a working page, verified Python-derived values, required checks, disclosed limits, and a focused PR; no follow-on research is implemented.

These are zero-noise conditional means and five fixed synthetic examples, not probabilistic forecasts, empirical financial data, or evidence of real-world causality. There is no carry, default, convexity, hedge basis, or subsequent random shocks in the portfolio illustration. It is not a pricing/risk engine. Baselines, Kalman filtering, JEPA, probabilistic modeling, deployment, and Metis integration remain outside scope. No formal usability, screen-reader, or cross-browser validation is claimed unless explicitly reported.

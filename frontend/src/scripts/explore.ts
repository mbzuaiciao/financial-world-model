import data from '../data/explore.json';

// Presentation only: all histories and unit paths originate in Python.
const magnitude = document.querySelector<HTMLInputElement>('#magnitude')!;
const horizon = document.querySelector<HTMLSelectElement>('#horizon')!;
const history = document.querySelector<HTMLSelectElement>('#history')!;
const reveal = document.querySelector<HTMLInputElement>('#reveal')!;
const groundTruth = document.querySelector<HTMLElement>('#ground-truth')!;
const app = document.querySelector<HTMLElement>('#explore-app')!;
const baseline = data.spread_intercept_bp;
const dollars = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 2 });
const number = (value: number, decimals = 3) => new Intl.NumberFormat('en-US', {
  minimumFractionDigits: decimals, maximumFractionDigits: decimals, useGrouping: false,
}).format(value);
const text = (id: string, value: string) => { document.getElementById(id)!.textContent = value; };
const pnl = (spread: number) => spread === baseline ? 0 : -50_000 * (spread - baseline);
const paths = () => data.scenarios.map(scenario => scenario.observations.map(
  row => baseline + Number(magnitude.value) * (row[0] - baseline),
));
const selectedHistory = () => data.histories[Number(history.value)];

// One small, page-local SVG routine for the five plots; not a charting framework.
function plot(id: string, series: { values: number[]; name: string; color: string; dashed?: boolean }[],
              unit: string, limits?: [number, number], selectedWeek?: number) {
  const svg = document.getElementById(id) as unknown as SVGSVGElement;
  if (!svg.clientWidth) return; // The educational states panel is initially hidden.
  const width = Math.max(280, svg.clientWidth);
  const height = 240, left = 62, right = width - 14, top = 18, bottom = 196;
  const values = series.flatMap(line => line.values);
  const low = limits ? limits[0] : Math.min(0, ...values);
  const high = limits ? limits[1] : Math.max(0, ...values);
  const padding = limits ? 0 : Math.max((high - low) * 0.08, 0.1);
  const min = low - padding, max = high + padding;
  const weeks = series[0].values.length - 1;
  const x = (week: number) => left + week / weeks * (right - left);
  const y = (value: number) => bottom - (value - min) / (max - min) * (bottom - top);
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  let markup = `<title id="${id}-title">${series.map(line => line.name).join(' and ')} (${unit})</title>
    <desc id="${id}-desc">Weeks 0 to ${weeks}. Vertical range ${number(min, 2)} to ${number(max, 2)} ${unit}. Numeric values are in the adjacent expandable table.</desc>`;
  for (let i = 0; i < 4; i++) {
    const value = min + (max - min) * i / 3;
    markup += `<line x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}" stroke="#d7dfd9" />
      <text x="${left - 9}" y="${y(value) + 4}" text-anchor="end" font-size="12" fill="#4c5c56">${number(value, 1)}</text>`;
  }
  for (const week of [0, Math.round(weeks / 2), weeks]) {
    markup += `<text x="${x(week)}" y="217" text-anchor="middle" font-size="12" fill="#4c5c56">${week}</text>`;
  }
  markup += `<text x="${(left + right) / 2}" y="237" text-anchor="middle" font-size="12" fill="#4c5c56">Week</text>`;
  if (selectedWeek !== undefined) markup += `<line x1="${x(selectedWeek)}" x2="${x(selectedWeek)}" y1="${top}" y2="${bottom}" stroke="#65766c" stroke-dasharray="3 4" />`;
  for (const line of series) {
    const points = line.values.map((value, week) => `${x(week)},${y(value)}`).join(' ');
    markup += `<polyline points="${points}" fill="none" stroke="${line.color}" stroke-width="2.4" ${line.dashed ? 'stroke-dasharray="6 4"' : ''} />`;
    if (selectedWeek !== undefined) markup += `<circle cx="${x(selectedWeek)}" cy="${y(line.values[selectedWeek])}" r="4" fill="${line.color}" />`;
  }
  svg.innerHTML = markup;
}

function fillTable(id: string, rows: string[][]) {
  const body = document.querySelector<HTMLTableSectionElement>(`#${id} tbody`)!;
  body.replaceChildren(...rows.map((row, week) => {
    const tr = document.createElement('tr');
    const th = document.createElement('th'); th.scope = 'row'; th.textContent = String(week); tr.append(th);
    row.forEach(value => { const td = document.createElement('td'); td.textContent = value; tr.append(td); });
    return tr;
  }));
}

function renderCharts() {
  const scaled = paths();
  plot('scenario-chart', [
    { values: scaled[0], name: 'Fundamental stress', color: '#225e52' },
    { values: scaled[1], name: 'Liquidity stress', color: '#8c482d', dashed: true },
  ], 'bp', [100, 160], Number(horizon.value));
  const chosen = selectedHistory();
  for (const [index, id, name] of [[0, 'spread-chart', 'Credit spread'],
      [1, 'equity-chart', 'Equity stress proxy'], [2, 'bid-ask-chart', 'Bid-ask stress proxy']] as const) {
    plot(id, [{ values: chosen.observations.map(row => row[index]), name, color: '#225e52' }], data.observation_units[index]);
  }
  if (reveal.checked) plot('states-chart', [
    { values: chosen.educational_ground_truth_states.map(row => row[0]), name: 'Fundamental stress', color: '#225e52' },
    { values: chosen.educational_ground_truth_states.map(row => row[1]), name: 'Liquidity stress', color: '#8c482d', dashed: true },
  ], 'state units');
}

function renderScenario() {
  const scaled = paths(), week = Number(horizon.value);
  const amount = Number(magnitude.value);
  text('magnitude-value', `${amount.toFixed(1)} state units`);
  magnitude.setAttribute('aria-valuetext', `${amount.toFixed(1)} state units`);
  text('scenario-summary', `Magnitude ${amount.toFixed(1)} state units. Both start at ${number(scaled[0][0])} bp. At week ${week}: fundamental ${number(scaled[0][week])} bp; liquidity ${number(scaled[1][week])} bp. Zero-noise conditional means.`);
  text('initial-pnl', dollars.format(pnl(scaled[0][0])));
  for (const [i, name] of ['fundamental', 'liquidity'].entries()) {
    text(`${name}-spread`, `Week ${week} · ${number(scaled[i][week])} bp`);
    text(`${name}-pnl`, dollars.format(pnl(scaled[i][week])));
  }
  fillTable('scenario-spreads', data.scenario_weeks.map(week => scaled.map(line => number(line[week], 6))));
  fillTable('scenario-pnl', data.scenario_weeks.map(week => scaled.map(line => dollars.format(pnl(line[week])))));
  renderCharts();
}

function renderHistory() {
  const chosen = selectedHistory(), first = chosen.observations[0], last = chosen.observations[99];
  text('history-summary', `${chosen.id} · 100 weekly observations, weeks 0–99. Spread at week 0: ${number(first[0])} bp; at week 99: ${number(last[0])} bp. ${reveal.checked ? 'Educational ground truth revealed separately.' : 'Only observations shown; hidden states are concealed.'}`);
  fillTable('history-table', chosen.observations.map(row => row.map(value => number(value))));
  groundTruth.hidden = !reveal.checked;
  if (reveal.checked) {
    const start = chosen.educational_ground_truth_states[0];
    text('states-summary', `Educational ground truth at week 0: fundamental ${number(start[0])}, liquidity ${number(start[1])} state units. Full history in the table below; unavailable to ordinary learners.`);
    fillTable('states-table', chosen.educational_ground_truth_states.map(row => row.map(value => number(value))));
  } else {
    // Remove hidden numeric displays when concealed; the educational JSON stays bundled.
    document.querySelector('#states-table tbody')!.replaceChildren();
    document.getElementById('states-chart')!.replaceChildren();
    text('states-summary', '');
  }
  renderCharts();
}

function reset() {
  magnitude.value = '1'; horizon.value = '4'; history.value = '0'; reveal.checked = false;
  app.querySelectorAll('details').forEach(details => { details.open = false; });
  renderScenario(); renderHistory();
}

magnitude.addEventListener('input', renderScenario);
horizon.addEventListener('change', renderScenario);
history.addEventListener('change', renderHistory);
reveal.addEventListener('change', renderHistory);
document.getElementById('reset')!.addEventListener('click', reset);
window.addEventListener('resize', renderCharts);
app.hidden = false;
reset();

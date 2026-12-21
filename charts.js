// ============================================================
//  AI Carbon Intelligence Dashboard — Chart Renderer
//  Builds all Chart.js instances
// ============================================================

const PALETTE = {
  green:      '#22c55e',
  greenLight: 'rgba(34,197,94,0.15)',
  red:        '#ef4444',
  redLight:   'rgba(239,68,68,0.15)',
  yellow:     '#eab308',
  teal:       '#14b8a6',
  tealLight:  'rgba(20,184,166,0.15)',
  blue:       '#3b82f6',
  blueLight:  'rgba(59,130,246,0.15)',
  purple:     '#a855f7',
  purpleLight:'rgba(168,85,247,0.15)',
  orange:     '#f97316',
  grid:       'rgba(255,255,255,0.05)',
  text:       'rgba(255,255,255,0.65)',
};

const CHART_JS_CDN = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js';
let chartLoadStarted = false;

function ensureChartLibrary() {
  if (window.Chart) return true;
  if (!chartLoadStarted) {
    chartLoadStarted = true;
    const script = document.createElement('script');
    script.src = CHART_JS_CDN;
    script.async = true;
    script.onload = () => window.dispatchEvent(new Event('chartjs-ready'));
    script.onerror = () => window.dispatchEvent(new Event('chartjs-unavailable'));
    document.head.appendChild(script);
  }
  return false;
}

function renderFallbackChart(id, values, color = PALETTE.teal, type = 'line') {
  ensureChartLibrary();
  const el = document.getElementById(id);
  if (!el) return;
  const ctx = el.getContext('2d');
  const rect = el.parentElement?.getBoundingClientRect() || { width: 320, height: 180 };
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(220, Math.floor(rect.width));
  const height = Math.max(120, Math.floor(rect.height));
  el.width = Math.floor(width * dpr);
  el.height = Math.floor(height * dpr);
  el.style.width = `${width}px`;
  el.style.height = `${height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const data = (values || []).map(Number).filter(Number.isFinite);
  if (!data.length) return;

  const pad = 18;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const span = Math.max(1, max - min);

  ctx.strokeStyle = PALETTE.grid;
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = pad + (height - pad * 2) * i / 4;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(width - pad, y);
    ctx.stroke();
  }

  if (type === 'bar') {
    const gap = Math.max(2, (width - pad * 2) / data.length * 0.22);
    const barW = Math.max(3, (width - pad * 2) / data.length - gap);
    ctx.fillStyle = color;
    data.forEach((v, i) => {
      const h = (height - pad * 2) * ((v - min) / span || 0.05);
      const x = pad + i * (barW + gap);
      ctx.fillRect(x, height - pad - h, barW, h);
    });
    return;
  }

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = pad + (width - pad * 2) * (data.length === 1 ? 0 : i / (data.length - 1));
    const y = height - pad - (height - pad * 2) * ((v - min) / span || 0.5);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

const CHART_DEFAULTS = {
  responsive:          true,
  maintainAspectRatio: false,
  animation:           { duration: 600, easing: 'easeInOutQuart' },
  plugins: {
    legend: { labels: { color: PALETTE.text, font: { family: 'Inter', size: 12 }, boxWidth: 12 } },
    tooltip: {
      backgroundColor: 'rgba(15,23,42,0.95)',
      titleColor: '#fff',
      bodyColor: PALETTE.text,
      borderColor: 'rgba(255,255,255,0.1)',
      borderWidth: 1,
      padding: 12,
      cornerRadius: 8,
    },
  },
  scales: {
    x: { grid: { color: PALETTE.grid }, ticks: { color: PALETTE.text, font: { size: 11 } } },
    y: { grid: { color: PALETTE.grid }, ticks: { color: PALETTE.text, font: { size: 11 } } },
  },
};

function mergeDeep(target, source) {
  if (typeof target !== 'object' || typeof source !== 'object') return source;
  const out = { ...target };
  for (const k of Object.keys(source)) {
    out[k] = (k in target && typeof target[k] === 'object') ? mergeDeep(target[k], source[k]) : source[k];
  }
  return out;
}
function cfg(extra) { return mergeDeep(JSON.parse(JSON.stringify(CHART_DEFAULTS)), extra); }

// ── Active chart registry for destroy/rebuild
const _charts = {};
function destroyChart(id) { if (_charts[id]) { _charts[id].destroy(); delete _charts[id]; } }
function getCtx(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (!ensureChartLibrary()) {
    const wrapper = el.closest('.chart-wrapper, .rec-sim-wrap, .kpi-footer');
    if (wrapper && !wrapper.querySelector('.chart-fallback')) {
      const fallback = document.createElement('div');
      fallback.className = 'chart-fallback';
      fallback.textContent = 'Chart library is loading...';
      wrapper.appendChild(fallback);
    }
    return null;
  }
  el.closest('.chart-wrapper, .rec-sim-wrap, .kpi-footer')?.querySelector('.chart-fallback')?.remove();
  destroyChart(id);
  return el.getContext('2d');
}

// ─────────────────────────────────────────────────────────────
//  1. TIME-SERIES CHART (energy + prediction + anomalies)
// ─────────────────────────────────────────────────────────────
function renderTimeSeriesChart(id, daily, anomalyDates) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, daily.map(d => d.kwh), PALETTE.teal, 'line');
  const ctx = getCtx(id); if (!ctx) return;

  const labels   = daily.map(d => d.date);
  const actuals  = daily.map(d => d.kwh);
  const preds    = daily.map(d => d.predicted);

  // FIX: anomalyDates is built from a.ts.slice(0,10) in app.js renderTimeSeries()
  //      daily.date is also YYYY-MM-DD from pt.ts.slice(0,10) in aggregateDaily()
  //      → they now always align. Mark the daily kwh value at anomaly dates.
  const anomPoints = daily.map(d => anomalyDates.has(d.date) ? d.kwh : null);

  const chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        // Predicted
        {
          label: 'Predicted', data: preds,
          borderColor: PALETTE.blue, backgroundColor: 'transparent',
          borderDash: [6, 4], pointRadius: 0, tension: 0.4, borderWidth: 2, order: 3,
        },
        // Actual
        {
          label: 'Actual', data: actuals,
          borderColor: PALETTE.teal, backgroundColor: PALETTE.tealLight,
          fill: true, pointRadius: 0, tension: 0.4, borderWidth: 2.5, order: 2,
        },
        // Anomalies
        {
          label: 'Anomaly', data: anomPoints, type: 'scatter',
          borderColor: PALETTE.red, backgroundColor: PALETTE.red,
          pointRadius: 6, pointStyle: 'circle', order: 1,
        },
      ],
    },
    options: cfg({
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: true },
        tooltip: {
          callbacks: {
            label: ctx => {
              const v = ctx.parsed.y;
              if (v == null) return null;
              return `${ctx.dataset.label}: ${v.toLocaleString()} kWh`;
            },
            footer: items => {
              const day = daily[items[0]?.dataIndex];
              if (!day) return '';
              const deviation = day.kwh - day.predicted;
              return `Actual − forecast: ${deviation >= 0 ? '+' : ''}${deviation.toFixed(2)} kWh`;
            }
          }
        }
      },
      scales: {
        x: { ticks: { maxTicksLimit: 12 } },
        y: { title: { display: true, text: 'kWh', color: PALETTE.text } },
      },
    }),
  });
  _charts[id] = chart;
}

// ─────────────────────────────────────────────────────────────
//  2. CO2 TREND CHART
// ─────────────────────────────────────────────────────────────
function renderCo2TrendChart(id, daily) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, daily.map(d => d.co2), PALETTE.orange, 'line');
  const ctx = getCtx(id); if (!ctx) return;

  const labels = daily.map(d => d.date);
  const co2    = daily.map(d => d.co2);

  // 7-day rolling average
  const rolling = co2.map((_, i) => {
    const slice = co2.slice(Math.max(0, i - 6), i + 1);
    return +(slice.reduce((a, b) => a + b, 0) / slice.length).toFixed(2);
  });

  _charts[id] = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Daily CO2 (kg)', data: co2,
          borderColor: PALETTE.orange, backgroundColor: 'rgba(249,115,22,0.12)',
          fill: true, pointRadius: 0, tension: 0.4, borderWidth: 2,
        },
        {
          label: '7-Day Avg', data: rolling,
          borderColor: PALETTE.yellow, backgroundColor: 'transparent',
          borderDash: [5,3], pointRadius: 0, tension: 0.4, borderWidth: 2,
        },
      ],
    },
    options: cfg({
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { ticks: { maxTicksLimit: 12 } },
        y: { title: { display: true, text: 'kg CO2', color: PALETTE.text } },
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  3. CO2 PER BUILDING BAR
// ─────────────────────────────────────────────────────────────
function renderCo2BarChart(id, buildingStats) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, buildingStats.map(b => b.co2), PALETTE.orange, 'bar');
  const ctx = getCtx(id); if (!ctx) return;

  const sorted = [...buildingStats].sort((a, b) => b.co2 - a.co2);
  const labels = sorted.map(b => b.name);
  const data   = sorted.map(b => b.co2);
  const colors = sorted.map(b =>
    b.cluster === 'Efficient'   ? PALETTE.green  :
    b.cluster === 'Normal'      ? PALETTE.teal   : PALETTE.red
  );

  _charts[id] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'CO2 (kg)', data, backgroundColor: colors, borderRadius: 6, borderSkipped: false }],
    },
    options: cfg({
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { maxRotation: 30 } },
        y: { title: { display: true, text: 'kg CO2', color: PALETTE.text } },
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  4. CARBON INTENSITY CHART (CO2/sqft and CO2/occupancy)
// ─────────────────────────────────────────────────────────────
function renderIntensityChart(id, buildingStats) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, buildingStats.map(b => b.co2 / (b.sqft || 1) * 1000), PALETTE.purple, 'bar');
  const ctx = getCtx(id); if (!ctx) return;

  const labels    = buildingStats.map(b => b.name);
  const perSqft   = buildingStats.map(b => +(b.co2 / b.sqft * 1000).toFixed(2));       // g/sqft
  const perPerson = buildingStats.map(b => +(b.co2 / (b.occupancy || 1)).toFixed(1));   // kg/person

  _charts[id] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'CO2 g/sqft',    data: perSqft,   backgroundColor: PALETTE.purple,  borderRadius: 6, yAxisID: 'y'  },
        { label: 'CO2 kg/person', data: perPerson,  backgroundColor: PALETTE.orange,  borderRadius: 6, yAxisID: 'y2' },
      ],
    },
    options: cfg({
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: {},
        y:  { title: { display: true, text: 'g CO2/sqft',   color: PALETTE.text }, position: 'left'  },
        y2: { title: { display: true, text: 'kg CO2/person', color: PALETTE.text }, position: 'right', grid: { drawOnChartArea: false } },
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  5. EFFICIENCY SCORE RADAR / HORIZONTAL BAR
// ─────────────────────────────────────────────────────────────
function renderEfficiencyChart(id, buildingStats) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, buildingStats.map(b => b.effScore), PALETTE.green, 'bar');
  const ctx = getCtx(id); if (!ctx) return;

  const sorted = [...buildingStats].sort((a,b) => b.effScore - a.effScore);
  const labels = sorted.map(b => b.name);
  const data   = sorted.map(b => b.effScore);
  const colors = sorted.map(b =>
    b.effScore >= 70 ? PALETTE.green : b.effScore >= 45 ? PALETTE.yellow : PALETTE.red
  );

  _charts[id] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Efficiency Score', data, backgroundColor: colors, borderRadius: 8, borderSkipped: false }],
    },
    options: cfg({
      indexAxis: 'y',
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, title: { display: true, text: 'Score (0-100)', color: PALETTE.text } },
        y: {},
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  6. PEAK LOAD HEATMAP (bar by hour)
// ─────────────────────────────────────────────────────────────
function renderPeakHeatmap(id, heatmap, peaks) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, heatmap.map(h => h.avg), PALETTE.blue, 'bar');
  const ctx = getCtx(id); if (!ctx) return;

  const peakSet = new Set(peaks.map(p => p.hour));
  const labels  = heatmap.map(h => `${String(h.hour).padStart(2,'0')}:00`);
  const data    = heatmap.map(h => h.avg);
  const colors  = heatmap.map(h => peakSet.has(h.hour) ? PALETTE.red : PALETTE.blue);

  _charts[id] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Avg kWh', data, backgroundColor: colors, borderRadius: 4 }],
    },
    options: cfg({
      plugins: {
        legend: { display: false },
        annotation: {},
      },
      scales: {
        x: { ticks: { maxRotation: 45 } },
        y: { title: { display: true, text: 'Avg kWh', color: PALETTE.text } },
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  7. MINI SPARKLINE (KPI card)
// ─────────────────────────────────────────────────────────────
function renderSparkline(id, data, color) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, data, color, 'line');
  const ctx = getCtx(id); if (!ctx) return;

  _charts[id] = new Chart(ctx, {
    type: 'line',
    data: {
      labels: data.map((_, i) => i),
      datasets: [{ data, borderColor: color, backgroundColor: color.replace(')', ',0.15)').replace('rgb', 'rgba'), fill: true, pointRadius: 0, tension: 0.4, borderWidth: 2 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 400 },
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: { x: { display: false }, y: { display: false } },
    },
  });
}

// ─────────────────────────────────────────────────────────────
//  8. COMPARISON CHART (two buildings side by side)
// ─────────────────────────────────────────────────────────────
function renderComparisonChart(id, dailyA, dailyB, labelA, labelB) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, dailyA.map(d => d.kwh), PALETTE.teal, 'line');
  const ctx = getCtx(id); if (!ctx) return;

  const labels = dailyA.map(d => d.date);

  _charts[id] = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: labelA, data: dailyA.map(d => d.kwh), borderColor: PALETTE.teal,   backgroundColor: PALETTE.tealLight,  fill: true, pointRadius: 0, tension: 0.4, borderWidth: 2.5 },
        { label: labelB, data: dailyB.map(d => d.kwh), borderColor: PALETTE.purple, backgroundColor: PALETTE.purpleLight, fill: true, pointRadius: 0, tension: 0.4, borderWidth: 2.5 },
      ],
    },
    options: cfg({
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { ticks: { maxTicksLimit: 12 } },
        y: { title: { display: true, text: 'kWh', color: PALETTE.text } },
      },
    }),
  });
}

// ─────────────────────────────────────────────────────────────
//  9. IMPACT SIMULATION DOUGHNUT
// ─────────────────────────────────────────────────────────────
function renderSimulationChart(id, rec, totalKwh) {
  if (!window.Chart && !ensureChartLibrary()) return renderFallbackChart(id, [Math.max(totalKwh - rec.saving, 0), rec.saving], PALETTE.green, 'bar');
  const ctx = getCtx(id); if (!ctx) return;
  const saving  = rec.saving;
  const remaining = totalKwh - saving;

  _charts[id] = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Remaining energy', 'Hypothetical reduction'],
      datasets: [{
        data: [remaining, saving],
        backgroundColor: [PALETTE.blueLight, PALETTE.green],
        borderColor:      ['rgba(255,255,255,0.05)', PALETTE.green],
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      cutout: '70%',
      animation: { duration: 600 },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: c => ` ${c.label}: ${(c.raw/1000).toFixed(1)} MWh` } },
      },
    },
  });
}

// ─────────────────────────────────────────────────────────────
//  Export
// ─────────────────────────────────────────────────────────────
window.Charts = {
  renderTimeSeriesChart,
  renderCo2TrendChart,
  renderCo2BarChart,
  renderIntensityChart,
  renderEfficiencyChart,
  renderPeakHeatmap,
  renderSparkline,
  renderComparisonChart,
  renderSimulationChart,
  PALETTE,
};

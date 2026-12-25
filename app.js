// ============================================================
//  AI Carbon Intelligence Dashboard — App Controller (API Version)
// ============================================================

(function () {
  'use strict';

  const {
    BUILDINGS,
    // REMOVED: buildDataset
    // ADDED:   fetchDataset
    fetchDataset, getDatasetToken, setDatasetToken,
    computeKPIs, computeBuildingStats,
    aggregateDaily, hourlyHeatmap, peakHours, filteredAnomalies,
    generateRecommendations, generateInsight, computeTrend,
  } = window.ESGData;

  const {
    renderTimeSeriesChart, renderCo2TrendChart, renderCo2BarChart,
    renderIntensityChart, renderEfficiencyChart, renderPeakHeatmap,
    renderSparkline, renderComparisonChart, renderSimulationChart,
    PALETTE,
  } = window.Charts;

  let _cache = {
    daily: [], buildingStats: [], heatmap: [], peaks: [], anomalies: [],
    kpis: {}, recs: [], daily_A: [], daily_B: [],
  };

  const state = {
    mode:              'overview',
    selectedBuildings: BUILDINGS.map(b => b.id),
    dateFrom: (() => { const d = new Date(); d.setDate(d.getDate() - 30); return d; })(),
    dateTo:   new Date(),
    compareA: 'B01',
    compareB: 'B03',
  };

  // REMOVED: let DS = buildDataset()  (synchronous fake data)
  // ADDED:   DS loaded asynchronously from API
  let DS = null;
  let requestSeq = 0;

  // ─────────────────────────────────────────────────────────
  //  LOADING STATE HELPERS
  // ─────────────────────────────────────────────────────────
  function showLoading(msg = 'Fetching data from AI backend...') {
    document.querySelectorAll('.kpi-value').forEach(el => {
      el.style.opacity = '0.3';
      el.textContent   = '...';
    });

    const btn = document.getElementById('refreshBtn');
    if (btn) { btn.disabled = true; btn.textContent = 'Loading...'; }
    setText('dashboardStatus', 'Loading data');

    showToast(msg);
  }

  function hideLoading() {
    const btn = document.getElementById('refreshBtn');
    if (btn) { btn.disabled = false; btn.textContent = 'Refresh'; }
    const source = getDatasetToken() ? 'Customer upload' : 'Historical demo · sample_real.json';
    const missing = DS?.missingActualCount ? ' · ' + DS.missingActualCount + ' missing actuals omitted from charts' : '';
    setText('dashboardStatus', source + ' (UTC) · CO₂ uses illustrative kg/kWh factors' + missing);
  }

  function showError(err) {
    hideLoading();
    setText('dashboardStatus', 'Analysis unavailable');
    document.querySelectorAll('.kpi-value').forEach(el => { el.textContent = 'Unavailable'; el.style.opacity = '1'; });
    DS = null;
    _cache = { daily: [], buildingStats: [], heatmap: [], peaks: [], anomalies: [], kpis: {}, recs: [] };
    document.querySelectorAll('.mode-panel').forEach(panel => panel.style.display = 'none');

    document.querySelectorAll('td[colspan]').forEach(td => {
      td.textContent = `Could not load data: ${err.message}`;
      td.style.color = 'var(--red, #ef4444)';
    });

    showToast(`API error: ${err.message}`);
  }

  // ─────────────────────────────────────────────────────────
  //  INIT
  // ─────────────────────────────────────────────────────────
  // REMOVED: function init() { DS = buildDataset(); setupControls(); render(); }
  // ADDED:   async init that awaits fetchDataset()
  function applyDataset(nextDS) {
      DS = nextDS;
      BUILDINGS.splice(0, BUILDINGS.length, ...nextDS.catalog);
      const dates = Object.values(DS.buildings).flatMap(b => b.series.map(p => p.ts.slice(0, 10))).sort();
      const last = dates[dates.length - 1];
      const first = new Date(last);
      first.setUTCDate(first.getUTCDate() - 29);
      document.getElementById('dateFrom').value = [first.toISOString().slice(0, 10), dates[0]].sort().pop();
      document.getElementById('dateTo').value = last;
      for (const id of ['dateFrom', 'dateTo']) {
        document.getElementById(id).min = dates[0];
        document.getElementById(id).max = last;
      }
      for (const id of ['buildingFilter', 'compareA', 'compareB']) {
        const el = document.getElementById(id);
        el.replaceChildren(...BUILDINGS.map(b => new Option(b.name, b.id, true, true)));
      }
      state.selectedBuildings = BUILDINGS.map(b => b.id);
      state.compareA = BUILDINGS[0].id;
      state.compareB = BUILDINGS[1]?.id || BUILDINGS[0].id;
      document.getElementById('compareA').value = state.compareA;
      document.getElementById('compareB').value = state.compareB;
      document.querySelector('[data-mode="comparison"]').disabled = BUILDINGS.length < 2;
      if (state.mode === 'comparison' && BUILDINGS.length < 2) document.querySelector('[data-mode="overview"]').click();
      updateDateRange('dateTo');
  }

  async function switchDataset(token) {
    const seq = ++requestSeq;
    const nextDS = await fetchDataset(token);
    if (seq !== requestSeq) throw new Error('Dataset request was superseded');
    setDatasetToken(token);
    applyDataset(nextDS);
    hideLoading();
  }

  async function init() {
    setupControls();
    window.CustomerIngestion?.setup(switchDataset);
    showLoading('Connecting to AI backend...');

    try {
      const seq = ++requestSeq;
      const nextDS = await fetchDataset();
      if (seq !== requestSeq) return;
      applyDataset(nextDS);
      hideLoading();
      showToast('Data loaded from backend');
    } catch (err) {
      showError(err);
    }
  }

  // ─────────────────────────────────────────────────────────
  //  CONTROLS WIRING  (unchanged except refreshBtn is now async)
  // ─────────────────────────────────────────────────────────
  function updateDateRange(changedId) {
    const fromEl = document.getElementById('dateFrom');
    const toEl = document.getElementById('dateTo');
    const from = new Date(fromEl.value);
    const to = new Date(toEl.value);

    if (Number.isNaN(from.getTime()) || Number.isNaN(to.getTime())) {
      showToast('Choose a valid date range');
      return;
    }

    if (from > to) {
      if (changedId === 'dateFrom') {
        toEl.value = fromEl.value;
      } else {
        fromEl.value = toEl.value;
      }
      showToast('Date range adjusted');
    }

    state.dateFrom = new Date(fromEl.value);
    state.dateTo = new Date(toEl.value);
    state.dateTo.setUTCDate(state.dateTo.getUTCDate() + 1);
    if (DS) render();
  }

  function closeMobileNav() {
    document.body.classList.remove('sidebar-open');
    document.getElementById('mobileMenuBtn')?.setAttribute('aria-expanded', 'false');
    const backdrop = document.getElementById('sidebarBackdrop');
    if (backdrop) backdrop.hidden = true;
  }

  function setupControls() {
    document.querySelectorAll('[data-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.mode = btn.dataset.mode;
        document.querySelectorAll('[data-mode]').forEach(b => {
          b.classList.remove('active');
          b.setAttribute('aria-selected', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        renderModeContent();
      });
    });

    const bSel = document.getElementById('buildingFilter');
    bSel.addEventListener('change', () => {
      const sel = Array.from(bSel.selectedOptions).map(o => o.value);
      state.selectedBuildings = sel.length ? sel : BUILDINGS.map(b => b.id);
      for (const id of ['compareA', 'compareB']) {
        const el = document.getElementById(id);
        const previous = el.value;
        el.replaceChildren(...BUILDINGS.filter(b => state.selectedBuildings.includes(b.id)).map(b => new Option(b.name, b.id)));
        if (state.selectedBuildings.includes(previous)) el.value = previous;
        state[id] = el.value;
      }
      const comparison = document.querySelector('[data-mode="comparison"]');
      comparison.disabled = state.selectedBuildings.length < 2;
      if (comparison.disabled && state.mode === 'comparison') {
        document.querySelector('[data-mode="overview"]').click();
      }
      if (DS) render();
    });

    document.getElementById('dateFrom').addEventListener('change', () => updateDateRange('dateFrom'));
    document.getElementById('dateTo').addEventListener('change', () => updateDateRange('dateTo'));

    ['compareA', 'compareB'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('change', () => { state[id] = el.value; renderComparison(); });
    });

    document.querySelectorAll('.nav-item[data-section]').forEach(item => {
      item.addEventListener('click', () => {
        document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
        item.classList.add('active');
        const el = document.getElementById(item.dataset.section);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
        closeMobileNav();
      });
    });

    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const sidebarBackdrop = document.getElementById('sidebarBackdrop');
    if (mobileMenuBtn) {
      mobileMenuBtn.addEventListener('click', () => {
        const isOpen = !document.body.classList.contains('sidebar-open');
        document.body.classList.toggle('sidebar-open', isOpen);
        mobileMenuBtn.setAttribute('aria-expanded', String(isOpen));
        if (sidebarBackdrop) sidebarBackdrop.hidden = !isOpen;
      });
    }
    if (sidebarBackdrop) sidebarBackdrop.addEventListener('click', closeMobileNav);

    document.querySelectorAll('[data-jump-section]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelector('[data-mode="overview"]')?.click();
        setTimeout(() => document.getElementById(btn.dataset.jumpSection)?.scrollIntoView({ behavior: 'smooth' }), 120);
      });
    });

    // REMOVED: refreshBtn = render() + showToast
    // ADDED:   refreshBtn re-fetches from API
    const refreshBtn = document.getElementById('refreshBtn');
    if (refreshBtn) {
      refreshBtn.addEventListener('click', async () => {
        const seq = ++requestSeq;
        showLoading('Refreshing data from AI backend...');
        try {
          const nextDS = await fetchDataset();
          if (seq !== requestSeq) return;
          DS = nextDS;
          BUILDINGS.splice(0, BUILDINGS.length, ...nextDS.catalog);
          hideLoading();
          render();
          showToast('Dashboard refreshed');
        } catch (err) {
          if (seq !== requestSeq) return;
          showError(err);
        }
      });
    }

    const exportBtn = document.getElementById('exportBtn');
    if (exportBtn) exportBtn.addEventListener('click', exportReport);

    window.addEventListener('chartjs-ready', () => {
      if (DS) render();
    });
    window.addEventListener('chartjs-unavailable', () => {
      showToast('Charts are temporarily unavailable');
    }, { once: true });

    document.addEventListener('click', e => {
      const panel = document.getElementById('detailPanel');
      if (panel && panel.classList.contains('open') &&
          !panel.contains(e.target) && !e.target.closest('.table-row') &&
          !e.target.closest('.rec-card') && !e.target.closest('.kpi-card')) {
        panel.classList.remove('open');
      }
    });
  }

  // ─────────────────────────────────────────────────────────
  //  MAIN RENDER  (unchanged — works on DS regardless of source)
  // ─────────────────────────────────────────────────────────
  function render() {
    if (!DS) return;

    const { dateFrom, dateTo, selectedBuildings } = state;

    const kpis          = computeKPIs(DS.buildings, dateFrom, dateTo, selectedBuildings);
    const buildingStats = computeBuildingStats(DS.buildings, dateFrom, dateTo, selectedBuildings);
    const statsSel      = buildingStats.filter(b => selectedBuildings.includes(b.id));
    const daily         = aggregateDaily(DS.buildings, selectedBuildings, dateFrom, dateTo);
    const heatmap       = hourlyHeatmap(DS.buildings, selectedBuildings, dateFrom, dateTo);
    const peaks         = peakHours(heatmap);
    const anomalies     = filteredAnomalies(DS.anomalies, selectedBuildings, dateFrom, dateTo);
    const recs          = generateRecommendations(statsSel, kpis, anomalies.length);
    const insights      = generateInsight(kpis, statsSel, anomalies, peaks);
    const trend         = computeTrend(DS.buildings, selectedBuildings, dateFrom, dateTo);

    _cache = { daily, buildingStats, statsSel, heatmap, peaks, anomalies, kpis, recs };

    renderKPIs(kpis, anomalies.length, trend, daily);
    renderTimeSeries(daily, anomalies);
    renderCo2Section(daily, statsSel);
    renderIntelligence(statsSel, heatmap, peaks);
    renderAnomalies(anomalies);
    renderRecommendations(recs, kpis);
    renderInsights(insights);
    renderDataQuality(daily, dateFrom);
    renderModeContent();
  }

  // ─────────────────────────────────────────────────────────
  //  KPI CARDS
  // ─────────────────────────────────────────────────────────
  function renderKPIs(kpis, anomalyCount, trend, daily) {
    setKPI('kpiEnergy',    fmtNum(kpis.totalKwh),       'kWh',      trend.pct, trend.pct < 0);
    setKPI('kpiCo2',       fmtNum(kpis.totalCo2),       'kg CO2',   trend.co2Pct, trend.co2Pct < 0);
    setKPI('kpiAvg',       kpis.avgConsumption + '',     'kWh/hr',   null,      true);
    setKPI('kpiIntensity', kpis.co2Intensity.toFixed(4), 'kg/sqft',  null,      false);
    setKPI('kpiEffScore',  kpis.efficiencyScore + '',    '/100',     null,      kpis.efficiencyScore >= 60);
    setKPI('kpiAnomalies', anomalyCount + '',             'detected', null,      anomalyCount === 0);

    const effCard = document.getElementById('kpiEffScore');
    if (effCard) {
      const eff = kpis.efficiencyScore;
      effCard.style.setProperty('--card-accent',
        eff >= 70 ? 'linear-gradient(90deg,#22c55e,#14b8a6)'
          : eff >= 45 ? 'linear-gradient(90deg,#eab308,#f97316)'
          : 'linear-gradient(90deg,#ef4444,#f97316)'
      );
    }

    const spark14 = daily.slice(-14);
    if (spark14.length > 1) {
      renderSparkline('kpiEnergySpark', spark14.map(d => d.kwh),      PALETTE.teal);
      renderSparkline('kpiCo2Spark',    spark14.map(d => d.co2),      PALETTE.orange);
      renderSparkline('kpiAvgSpark',    spark14.map(d => d.kwh / 24), PALETTE.blue);
    }
  }

  function setKPI(id, value, unit, pct, isGood) {
    const card = document.getElementById(id);
    if (!card) return;

    const valEl = card.querySelector('.kpi-value');
    if (valEl) { valEl.style.opacity = '0.4'; valEl.textContent = value; setTimeout(() => valEl.style.opacity = '1', 80); }

    const unitEl = card.querySelector('.kpi-unit');
    if (unitEl) unitEl.textContent = unit;

    const badge = card.querySelector('.kpi-trend');
    if (!badge) return;

    if (pct != null) {
      badge.textContent = `${pct >= 0 ? '↑' : '↓'} ${Math.abs(pct)}%`;
      badge.className   = `kpi-trend ${isGood ? 'good' : 'bad'}`;
    } else if (id === 'kpiEnergy' || id === 'kpiCo2') {
      badge.textContent = 'Comparison unavailable';
      badge.className = 'kpi-trend';
    } else {
      const isEff = id === 'kpiEffScore';
      badge.textContent = isGood
        ? (isEff ? '✓ Efficient' : '✓ Good')
        : (isEff ? '⚠ Needs Work' : '⚠ Review');
      badge.className = `kpi-trend ${isGood ? 'good' : 'bad'}`;
    }
  }

  function escapeText(value) {
    const element = document.createElement('span');
    element.textContent = String(value);
    return element.innerHTML;
  }

  function fmtNum(n) {
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + 'M';
    if (n >= 1_000)     return (n / 1_000).toFixed(1)     + 'K';
    return n.toLocaleString();
  }

  // ─────────────────────────────────────────────────────────
  //  CHART SECTIONS  (all unchanged — data shape is identical)
  // ─────────────────────────────────────────────────────────
  function renderTimeSeries(daily, anomalies) {
    // FIX: String() wrapper handles cases where a.ts is not a plain string (e.g. Date object)
    const anomalyDates = new Set(anomalies.map(a => String(a.ts).slice(0, 10)));
    renderTimeSeriesChart('timeSeriesChart', daily, anomalyDates);
  }

  function renderCo2Section(daily, statsSel) {
    renderCo2TrendChart('co2TrendChart', daily);
    renderCo2BarChart('co2BarChart', statsSel);
    renderIntensityChart('intensityChart', statsSel);
  }

  function renderIntelligence(statsSel, heatmap, peaks) {
    renderEfficiencyChart('efficiencyChart', statsSel);
    renderClusterTable(statsSel);
    renderPeakHeatmap('peakHeatmapChart', heatmap, peaks);
    renderPeakList(peaks);
  }

  function renderClusterTable(statsSel) {
    const tbody = document.getElementById('clusterTableBody');
    if (!tbody) return;
    const sorted = [...statsSel].sort((a, b) => b.effScore - a.effScore);
    tbody.innerHTML = sorted.map(b => `
      <tr class="table-row" tabindex="0" role="button" onclick="window.App.drillBuilding('${b.id}')" onkeydown="window.App.activateRow(event, () => window.App.drillBuilding('${b.id}'))">
        <td>${b.name}</td>
        <td>${fmtNum(b.kwh)} kWh</td>
        <td style="font-family:'JetBrains Mono',monospace;font-weight:700">${b.effScore}</td>
        <td><span class="cluster-badge cluster-${b.cluster.toLowerCase()}">${clusterIcon(b.cluster)} ${b.cluster}</span></td>
      </tr>
    `).join('');
  }

  function clusterIcon(c) {
    return { Efficient: 'OK', Normal: 'MID', Inefficient: 'LOW' }[c] || 'N/A';
  }

  function renderPeakList(peaks) {
    const el = document.getElementById('peakList');
    if (!el) return;
    el.innerHTML = peaks.map((p, i) => `
      <div class="peak-item">
        <span class="peak-icon">#${i + 1}</span>
        <div class="peak-info">
          <strong>${String(p.hour).padStart(2,'0')}:00 - ${String((p.hour+1)%24).padStart(2,'0')}:00</strong>
          <span>${p.avg.toFixed(0)} kWh avg/hr</span>
        </div>
        <div class="peak-bar-bg">
          <div class="peak-bar" style="width:${peaks[0].avg ? Math.round(p.avg / peaks[0].avg * 100) : 0}%"></div>
        </div>
      </div>
    `).join('');
  }

  // ─────────────────────────────────────────────────────────
  //  ANOMALIES
  //  CHANGED: building name lookup uses building_id (string) from API
  // ─────────────────────────────────────────────────────────
  function renderAnomalies(anomalies) {
    const tbody = document.getElementById('anomalyTableBody');
    if (!tbody) return;

    document.getElementById('anomalyCount').textContent = anomalies.length;

    if (!anomalies.length) {
      tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--green);padding:24px">No anomalies in this period</td></tr>';
      return;
    }

    tbody.innerHTML = anomalies.slice(0, 30).map(a => {
      // CHANGED: API uses building_id (could be numeric string or "B01" etc)
      const bname  = BUILDINGS.find(b => b.id === String(a.building_id))?.name || a.building_id;
      const sc     = a.anomaly_score;
      const sColor = sc > 85 ? PALETTE.red : sc > 70 ? PALETTE.orange : PALETTE.yellow;
      return `
        <tr class="table-row" tabindex="0" role="button" onclick="window.App.clickAnomaly('${a.ts}','${a.building_id}')" onkeydown="window.App.activateRow(event, () => window.App.clickAnomaly('${a.ts}','${a.building_id}'))">
          <td style="font-size:0.75rem">${new Date(a.ts).toLocaleString()}</td>
          <td>${bname}</td>
          <td>
            <div class="score-bar">
              <div class="score-fill" style="width:${sc}%;background:${sColor}"></div>
              <span style="color:${sColor}">${sc}</span>
            </div>
          </td>
          <td><span class="severity-badge severity-${(a.severity||'medium').toLowerCase()}">${a.severity||'Medium'}</span></td>
        </tr>`;
    }).join('');
  }

  // ─────────────────────────────────────────────────────────
  //  RECOMMENDATIONS & INSIGHTS  (unchanged)
  // ─────────────────────────────────────────────────────────
  function renderRecommendations(recs, kpis) {
    const container = document.getElementById('recsContainer');
    if (!container) return;
    container.innerHTML = recs.map(rec => `
      <div class="rec-card priority-${rec.priority.toLowerCase()}" id="rec-${rec.id}"
           tabindex="0" role="button" onclick="window.App.clickRec('${rec.id}')" onkeydown="window.App.activateRow(event, () => window.App.clickRec('${rec.id}'))">
        <div class="rec-header">
          <span class="rec-icon">${rec.icon}</span>
          <div class="rec-meta">
            <h4>${rec.title}</h4>
            <span class="priority-badge priority-${rec.priority.toLowerCase()}">${priorityIcon(rec.priority)} ${rec.priority}</span>
          </div>
        </div>
        <p class="rec-action"><strong>Action:</strong> ${rec.action}</p>
        <div class="rec-impact">
          <span class="impact-badge">${rec.impact}</span>
          <span class="saving-badge">${(rec.saving/1000).toFixed(1)} MWh hypothetical reduction</span>
        </div>
        <div class="rec-sim-wrap">
          <canvas id="simChart-${rec.id}" height="100"></canvas>
        </div>
        <details class="rec-why">
          <summary>Why this recommendation?</summary>
          <p>${rec.explanation}</p>
        </details>
      </div>
    `).join('');

    requestAnimationFrame(() => {
      recs.forEach(rec => renderSimulationChart(`simChart-${rec.id}`, rec, kpis.totalKwh));
    });
  }

  function priorityIcon(p) {
    return { Critical: 'P0', High: 'P1', Medium: 'P2', Low: 'P3' }[p] || 'PX';
  }

  function renderInsights(insights) {
    const el = document.getElementById('insightsList');
    if (!el) return;
    el.innerHTML = insights.map((ins, i) => `
      <div class="insight-item" style="animation-delay:${i * 90}ms">${ins}</div>
    `).join('');
  }

  // ─────────────────────────────────────────────────────────
  //  DATA QUALITY  (unchanged)
  // ─────────────────────────────────────────────────────────
  function renderDataQuality(daily, dateFrom) {
    const expectedDays = Math.max(1, Math.ceil((state.dateTo - dateFrom) / 86400000));
    const completeness = Math.min(100, Math.round(daily.length / expectedDays * 100));
    const missing      = Math.max(0, expectedDays - daily.length);
    const lastUpdated  = daily.length ? new Date(daily[daily.length - 1].date).toLocaleDateString() : '--';

    setText('dqCompleteness', `${completeness}%`);
    setText('dqMissing',      missing);
    setText('dqLastUpdated',  lastUpdated);
    setText('dqBuildings',    state.selectedBuildings.length);

    const bar = document.getElementById('dqBar');
    if (bar) bar.style.width = `${completeness}%`;
  }

  function setText(id, val) { const e = document.getElementById(id); if (e) e.textContent = val; }

  // ─────────────────────────────────────────────────────────
  //  MODE SWITCHING  (unchanged)
  // ─────────────────────────────────────────────────────────
  function renderModeContent() {
    document.querySelectorAll('.mode-panel').forEach(p => p.style.display = 'none');
    if (!DS) return;
    const panel = document.getElementById(`mode-${state.mode}`);
    if (panel) panel.style.display = 'block';

    if (state.mode === 'deep')       setTimeout(renderDeepMode,   60);
    if (state.mode === 'comparison') setTimeout(renderComparison, 60);
  }

  function renderDeepMode() {
    const { daily, buildingStats, statsSel, heatmap, peaks, anomalies } = _cache;
    if (!daily.length) return;
    const anomalyDates = new Set(anomalies.map(a => String(a.ts).slice(0, 10)));
    renderTimeSeriesChart('deepTimeSeriesChart', daily, anomalyDates);
    renderEfficiencyChart('deepEffChart',        statsSel || buildingStats);
    renderCo2BarChart('deepCo2Bar',              statsSel || buildingStats);
    renderPeakHeatmap('deepPeakChart',           heatmap, peaks);
    renderIntensityChart('deepIntensityChart',   statsSel || buildingStats);
  }

  function renderComparison() {
    const { compareA, compareB, dateFrom, dateTo } = state;
    if (!DS || compareA === compareB) return;
    const dailyA = aggregateDaily(DS.buildings, [compareA], dateFrom, dateTo);
    const dailyB = aggregateDaily(DS.buildings, [compareB], dateFrom, dateTo);
    const nameA  = BUILDINGS.find(b => b.id === compareA)?.name || compareA;
    const nameB  = BUILDINGS.find(b => b.id === compareB)?.name || compareB;
    renderComparisonChart('compChart', dailyA, dailyB, nameA, nameB);
    renderComparisonStats(compareA, compareB);
  }

  function renderComparisonStats(idA, idB) {
    const bs = _cache.buildingStats || [];
    const a  = bs.find(b => b.id === idA) || {};
    const b  = bs.find(b => b.id === idB) || {};
    const rows = [
      { label: 'Total Energy (kWh)', va: fmtNum(a.kwh||0), vb: fmtNum(b.kwh||0), aWins: (a.kwh||0) <= (b.kwh||0) },
      { label: 'Total CO2 (kg)',     va: fmtNum(a.co2||0), vb: fmtNum(b.co2||0), aWins: (a.co2||0) <= (b.co2||0) },
      { label: 'Efficiency Score',   va: `${a.effScore||0}/100`, vb: `${b.effScore||0}/100`, aWins: (a.effScore||0) >= (b.effScore||0) },
      { label: 'Cluster',            va: `${clusterIcon(a.cluster||'')} ${a.cluster||'--'}`, vb: `${clusterIcon(b.cluster||'')} ${b.cluster||'--'}`, aWins: null },
      { label: 'CO2 g/sqft',        va: ((a.co2||0)/(a.sqft||1)*1000).toFixed(1), vb: ((b.co2||0)/(b.sqft||1)*1000).toFixed(1), aWins: ((a.co2||0)/(a.sqft||1)) <= ((b.co2||0)/(b.sqft||1)) },
      { label: 'Anomalies',          va: a.anomalyCount||0, vb: b.anomalyCount||0, aWins: (a.anomalyCount||0) <= (b.anomalyCount||0) },
    ];
    const tbody = document.getElementById('compTableBody');
    if (!tbody) return;
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td class="comp-metric">${r.label}</td>
        <td class="comp-a" style="color:${r.aWins === true ? PALETTE.green : r.aWins === false ? PALETTE.red : PALETTE.teal}">${r.va}</td>
        <td class="comp-b" style="color:${r.aWins === false ? PALETTE.green : r.aWins === true ? PALETTE.red : PALETTE.purple}">${r.vb}</td>
      </tr>
    `).join('');
  }

  // ─────────────────────────────────────────────────────────
  //  DRILL-DOWN HANDLERS  (unchanged)
  // ─────────────────────────────────────────────────────────
  function clickAnomaly(ts, buildingId) {
    const bname  = BUILDINGS.find(b => b.id === String(buildingId))?.name || buildingId;
    const bStats = (_cache.buildingStats || []).find(b => b.id === String(buildingId)) || {};
    const relRec = (_cache.recs || []).find(r => r.explanation && r.explanation.includes('anomal'));
    showDetailPanel(`
      <h3>Anomaly Detail</h3>
      <p><strong>Timestamp:</strong> ${new Date(ts).toLocaleString()}</p>
      <p><strong>Building:</strong> ${bname}</p>
      <p><strong>Efficiency Score:</strong> ${bStats.effScore ?? '--'}/100</p>
      <p style="margin-top:10px;padding:10px;background:var(--red-dim);border-radius:6px;border-left:3px solid var(--red)">
        <strong>Recommended Action:</strong> Review equipment logs and HVAC override records for this timestamp. Cross-check with occupancy sensor data.
      </p>
      ${relRec ? `<p style="margin-top:8px;font-size:0.72rem;color:var(--text-muted)">Related recommendation: <strong>${relRec.title}</strong></p>` : ''}
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:14px">
        <button class="btn-secondary" onclick="window.App.drillBuilding('${buildingId}')">Building Profile</button>
        <button class="btn-secondary" onclick="window.App.closeDetailPanel()">Close</button>
      </div>
    `);
  }

  function drillBuilding(buildingId) {
    const meta  = BUILDINGS.find(b => b.id === String(buildingId)) || {};
    const bs    = (_cache.buildingStats || []).find(b => b.id === String(buildingId)) || {};
    const anoms = (_cache.anomalies || []).filter(a => String(a.building_id) === String(buildingId)).length;
    const effColor = bs.effScore >= 70 ? PALETTE.green : bs.effScore >= 45 ? PALETTE.yellow : PALETTE.red;
    showDetailPanel(`
      <h3>${bs.name || buildingId}</h3>
      <p style="color:var(--text-muted);font-size:0.72rem;margin-bottom:14px">${escapeText(meta.type || '')} / ${(meta.sqft||0).toLocaleString()} sqft / ${meta.occupancy||0} occupants</p>
      <div class="drill-grid">
        <div class="drill-stat"><div class="drill-label">Total Energy</div><div class="drill-val" style="color:var(--teal)">${fmtNum(bs.kwh||0)} kWh</div></div>
        <div class="drill-stat"><div class="drill-label">Total CO2</div><div class="drill-val" style="color:var(--orange)">${fmtNum(bs.co2||0)} kg</div></div>
        <div class="drill-stat"><div class="drill-label">Efficiency Score</div><div class="drill-val" style="color:${effColor}">${bs.effScore??'--'}/100</div></div>
        <div class="drill-stat"><div class="drill-label">Cluster</div><div class="drill-val">${clusterIcon(bs.cluster||'')} ${bs.cluster||'--'}</div></div>
        <div class="drill-stat"><div class="drill-label">Anomalies</div><div class="drill-val" style="color:${anoms>0?PALETTE.red:PALETTE.green}">${anoms}</div></div>
        <div class="drill-stat"><div class="drill-label">Avg kWh/hr</div><div class="drill-val">${bs.avgKwh||'--'}</div></div>
      </div>
      <button class="btn-secondary" onclick="window.App.closeDetailPanel()">Close</button>
    `);
  }

  function clickRec(recId) {
    const rec = (_cache.recs || []).find(r => r.id === recId);
    if (!rec) return;
    showDetailPanel(`
      <h3>${rec.icon} ${rec.title}</h3>
      <div style="display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap">
        <span class="priority-badge priority-${rec.priority.toLowerCase()}">${priorityIcon(rec.priority)} ${rec.priority}</span>
        <span class="impact-badge">${rec.impact}</span>
      </div>
      <p><strong style="color:var(--teal)">Action:</strong> ${rec.action}</p>
      <p style="margin-top:10px"><strong>Hypothetical reduction:</strong> ${(rec.saving/1000).toFixed(1)} MWh</p>
      <div style="margin-top:12px;padding:10px;background:rgba(255,255,255,0.03);border-radius:6px;border-left:3px solid var(--teal)">
        <strong>Why?</strong> ${rec.explanation}
      </div>
      <button class="btn-secondary" onclick="window.App.closeDetailPanel()">Close</button>
    `);
  }

  function showDetailPanel(html) {
    const panel = document.getElementById('detailPanel');
    if (!panel) return;
    panel.innerHTML = html;
    panel.classList.add('open');
  }

  function closeDetailPanel() {
    document.getElementById('detailPanel')?.classList.remove('open');
  }

  function activateRow(event, action) {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    action();
  }

  // ─────────────────────────────────────────────────────────
  //  TOAST  (unchanged)
  // ─────────────────────────────────────────────────────────
  function showToast(msg) {
    const toast = document.getElementById('toast');
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 2500);
  }

  // ─────────────────────────────────────────────────────────
  //  EXPORT  (unchanged)
  // ─────────────────────────────────────────────────────────
  function exportReport() {
    const { kpis, recs, buildingStats, anomalies } = _cache;
    if (!DS || !kpis || !Object.keys(kpis).length) {
      showToast('No report data available yet');
      return;
    }
    const lines = [
      '==================================================',
      '  CarbonWise AI - ESG Report',
      '==================================================',
      `Generated: ${new Date().toLocaleString()}`,
      `Date Range: ${state.dateFrom.toISOString().slice(0,10)} to ${new Date(state.dateTo - 1).toISOString().slice(0,10)}`,
      '',
      'KEY METRICS',
      `Total Energy Consumption : ${(kpis.totalKwh/1000).toFixed(1)} MWh`,
      `Total CO2 Emissions      : ${(kpis.totalCo2/1000).toFixed(1)} tCO2`,
      `Avg Hourly Consumption   : ${kpis.avgConsumption} kWh/hr`,
      `CO2 Intensity            : ${kpis.co2Intensity} kg/sqft`,
      `Fleet Efficiency Score   : ${kpis.efficiencyScore}/100`,
      `Anomalies Detected       : ${anomalies.length}`,
      '',
      'BUILDING RANKINGS',
      ...(buildingStats||[]).map((b,i) =>
        `${i+1}. ${b.name.padEnd(18)} Score:${b.effScore}/100  CO2:${fmtNum(b.co2)} kg  [${b.cluster}]`
      ),
      '',
      'TOP RECOMMENDATIONS',
      ...(recs||[]).map((r,i) =>
        `${i+1}. [${r.priority}] ${r.title}\n   - ${r.impact}\n   - ${r.action}`
      ),
    ];

    const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
    const a    = document.createElement('a');
    a.href     = URL.createObjectURL(blob);
    a.download = `esg_report_${new Date().toISOString().slice(0,10)}.txt`;
    a.click();
    showToast('Report downloaded');
  }

  // ─────────────────────────────────────────────────────────
  //  PUBLIC API
  // ─────────────────────────────────────────────────────────
  window.App = { drillBuilding, clickAnomaly, clickRec, closeDetailPanel, activateRow };

  // ─────────────────────────────────────────────────────────
  //  BOOT
  // ─────────────────────────────────────────────────────────
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();

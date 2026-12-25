// ============================================================
//  AI Carbon Intelligence Dashboard â€” Data Engine (API Version)
//  Replaces all Math.random / static generators with real API calls
// ============================================================

const BUILDINGS = [];

const API_URL = window.CARBONWISE_API_URL || (
  ["localhost", "127.0.0.1"].includes(window.location.hostname)
    ? "http://localhost:8000/run"
    : "/run"
);

// â”€â”€ Build input payload for the API (last 30 days, all buildings, hourly)
let datasetToken = null;
try { datasetToken = window.sessionStorage.getItem('carbonwise.dataset'); } catch (_) {}

function getDatasetToken() { return datasetToken; }
function setDatasetToken(token) {
  datasetToken = token;
  try {
    if (token) window.sessionStorage.setItem('carbonwise.dataset', token);
    else window.sessionStorage.removeItem('carbonwise.dataset');
  } catch (_) {}
}

async function submitIngestion(operation, upload) {
  const endpoint = API_URL.replace(/\/run\/?$/, '/api/ingestion/' + operation);
  const response = await fetch(endpoint, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(upload)
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body.detail;
    throw new Error(typeof detail === 'string' ? detail : detail?.errors?.join(' · ') || 'Upload failed (' + response.status + ')');
  }
  return body;
}

async function fetchDataset(token = datasetToken) {
  const response = await fetch(API_URL, token ? { headers: { 'X-CarbonWise-Dataset': token } } : {});
  if (!response.ok) throw new Error(`API error: ${response.status} ${response.statusText}`);
  const records = await response.json();
  const catalog = [];
  records.forEach(r => {
    const id = String(r.building_id);
    if (!catalog.some(b => b.id === id)) {
      catalog.push({ id, name: "Building " + id, sqft: r.square_feet, type: r.primary_use });
    }
  });
  return { ..._transformApiResponse(records, Boolean(token), catalog), catalog };
}

// â”€â”€ Transform flat API records â†’ { buildings, anomalies } (same shape as old buildDataset)
function _transformApiResponse(records, customer = false, catalog = BUILDINGS) {
  const buildings = Object.create(null);
  let missingActualCount = 0;
  const allAnomalies = [];

  // Init buildings
  catalog.forEach(b => {
    buildings[b.id] = { meta: b, series: [] };
  });

  records.forEach(r => {

    // âœ… Fix building_id mapping
    const bid = catalog.find(
      b => String(b.id) === String(r.building_id)
    )?.id || String(r.building_id);

    // âœ… Ensure building exists
    if (!buildings[bid]) {
      buildings[bid] = {
        meta: { id: bid, name: "Unknown", sqft: 10000 },
        series: []
      };
    }

    // â”€â”€ FIXES â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // BUG 1: predicted was falling to 0 when r.deviation was null
    //        because actual = predicted + null = NaN â†’ both lines disappeared
    // BUG 2: anomaly_score was double-scaled (Ã—100 here + Ã—100 in app.py) â†’ 8500
    //        fix: app.py already returns 0-100, just clamp it here
    // Missing customer actuals are excluded from observed charts, never counted as zero.
    if (customer && r.meter_reading == null) {
      missingActualCount++;
      return;
    }
    // Preserve measured zero and reject unavailable analysis.
    if (["meter_reading", "prediction", "CO2", "anomaly_flag", "anomaly_score"].some(
      field => r[field] == null || !Number.isFinite(Number(r[field]))
    )) {
      throw new Error("Analysis unavailable for one or more readings");
    }
    const predicted = Number(r.prediction);
    const actual = Number(r.meter_reading);
    const deviation    = +(actual - predicted).toFixed(4);
    const co2          = Number(r.CO2);
    const isAnomaly    = r.anomaly_flag === 1 || r.anomaly_flag === true;
    const anomalyScore = Math.min(100, Math.max(0, Math.round(Number(r.anomaly_score) || 0)));

    // âœ… push real data
    buildings[bid].series.push({
      ts: r.timestamp,
      actual: actual,
      predicted: predicted,
      co2: co2,
      deviation: deviation,
      isAnomaly: isAnomaly,
      anomalyScore: anomalyScore,
    });

    // âœ… anomalies
    if (isAnomaly) {
      const severity = r.severity;

      allAnomalies.push({
        ts: r.timestamp,
        building_id: bid,
        anomaly_score: anomalyScore,
        value: actual,
        severity,
      });
    }
  });

  return {
    buildings,
    missingActualCount,
    anomalies: allAnomalies.sort((a, b) => b.anomaly_score - a.anomaly_score),
  };
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
//  All aggregation functions below are UNCHANGED from original.
//  They only operate on the already-loaded DS object.
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

function computeKPIs(buildings, dateFrom, dateTo, buildingIds = Object.keys(buildings)) {
  buildings = Object.fromEntries(Object.entries(buildings).filter(([id]) => buildingIds.includes(id)));
  let totalKwh = 0, totalCo2 = 0, totalSqft = 0, pointCount = 0;
  const numBldgs = Object.keys(buildings).length;

  Object.values(buildings).forEach(({ meta, series }) => {
    series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t >= dateFrom && t < dateTo) {
        totalKwh  += pt.actual;
        totalCo2  += pt.co2;
        pointCount++;
      }
    });
    totalSqft += meta.sqft;
  });

  const avgConsumption    = pointCount ? totalKwh / pointCount : 0;
  const co2Intensity      = totalSqft  ? totalCo2 / totalSqft  : 0;
  const co2PerHourPerSqft = (pointCount && totalSqft && numBldgs)
    ? totalCo2 * numBldgs / pointCount / totalSqft
    : 0;
  const efficiencyScore = Math.max(0, Math.min(100, Math.round(100 - co2PerHourPerSqft * 7000)));

  return {
    totalKwh:       totalKwh,
    totalCo2:       totalCo2,
    avgConsumption: +avgConsumption.toFixed(1),
    co2Intensity:   +co2Intensity.toFixed(4),
    efficiencyScore,
  };
}

function computeBuildingStats(buildings, dateFrom, dateTo, buildingIds = Object.keys(buildings)) {
  buildings = Object.fromEntries(Object.entries(buildings).filter(([id]) => buildingIds.includes(id)));
  return Object.values(buildings).map(({ meta, series }) => {
    let kwh = 0, co2 = 0, anomalyCount = 0, pts = 0;
    series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t >= dateFrom && t < dateTo) {
        kwh += pt.actual; co2 += pt.co2; pts++;
        if (pt.isAnomaly) anomalyCount++;
      }
    });
    const avgKwh            = pts ? kwh / pts : 0;
    const co2Intensity      = meta.sqft ? co2 / meta.sqft : 0;
    const co2PerHourPerSqft = (pts && meta.sqft) ? co2 / pts / meta.sqft : 0;
    const effScore  = Math.max(0, Math.min(100, Math.round(100 - co2PerHourPerSqft * 7000)));
    const cluster   = effScore >= 70 ? 'Efficient' : effScore >= 45 ? 'Normal' : 'Inefficient';
    return {
      ...meta, kwh: kwh, co2: co2, avgKwh: +avgKwh.toFixed(1),
      co2Intensity: +co2Intensity.toFixed(4), co2PerHourPerSqft: +co2PerHourPerSqft.toFixed(6),
      effScore, cluster, anomalyCount,
    };
  }).sort((a, b) => b.co2 - a.co2);
}

function aggregateDaily(buildings, buildingIds, dateFrom, dateTo) {
  const map = {};
  buildingIds.forEach(bid => {
    if (!buildings[bid]) return;
    buildings[bid].series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t < dateFrom || t >= dateTo) return;
      const day = String(pt.ts).slice(0, 10);   // FIX: String() handles null/undefined safely
      if (!map[day]) map[day] = { kwh: 0, co2: 0, predicted: 0 };
      map[day].kwh       += pt.actual;
      map[day].co2       += pt.co2;
      map[day].predicted += pt.predicted;
    });
  });
  return Object.entries(map).sort(([a], [b]) => a.localeCompare(b))
    .map(([date, v]) => ({
      date,
      kwh:       v.kwh,
      co2:       v.co2,
      predicted: v.predicted,
    }));
}

function hourlyHeatmap(buildings, buildingIds, dateFrom, dateTo) {
  const buckets = Array.from({ length: 24 }, () => ({ sum: 0, n: 0 }));
  buildingIds.forEach(bid => {
    if (!buildings[bid]) return;
    buildings[bid].series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t < dateFrom || t >= dateTo) return;
      const h = t.getUTCHours();
      buckets[h].sum += pt.actual;
      buckets[h].n++;
    });
  });
  return buckets.map((b, h) => ({ hour: h, avg: b.n ? +(b.sum / b.n).toFixed(1) : 0 }));
}

function peakHours(heatmap) {
  return [...heatmap].sort((a, b) => b.avg - a.avg).slice(0, 3);
}

function filteredAnomalies(allAnomalies, buildingIds, dateFrom, dateTo) {
  return allAnomalies.filter(a => {
    const t = new Date(a.ts);
    return buildingIds.includes(a.building_id) && t >= dateFrom && t < dateTo;
  });
}

function generateRecommendations(buildingStats, kpis, anomalyCount) {
  const recs = [];

  recs.push({
    id: 'R01', title: 'Optimize HVAC Peak Schedule',
    action: 'Shift HVAC operation to 6-8 AM pre-cooling; reduce 2-5 PM runtime by 30%.',
    impact: 'Illustrative 18% reduction of selected energy', priority: 'Critical', icon: 'HVAC',
    saving: Math.round(kpis.totalKwh * 0.18),
    explanation: 'Review HVAC schedules and equipment-level readings before estimating the effect.',
  });

  const inefficient = buildingStats.filter(b => b.cluster === 'Inefficient');
  if (inefficient.length) {
    recs.push({
      id: 'R02', title: `Retrofit Lighting in ${inefficient[0].name}`,
      action: 'Replace T8 fluorescent fixtures with LED (5,000K, 90 CRI) in all common areas.',
      impact: 'Illustrative 22% reduction of selected energy', priority: 'High', icon: 'LED',
      saving: Math.round(kpis.totalKwh * 0.22),
      explanation: `Review fixture types and lighting sub-meter data before estimating the effect.`,
    });
  }

  if (anomalyCount > 5) {
    recs.push({
      id: 'R03', title: 'Investigate Anomalous Load Spikes',
      action: `Audit ${anomalyCount} detected anomalies - prioritize critical-severity events first.`,
      impact: 'Illustrative 8% reduction of selected energy', priority: 'High', icon: 'Risk',
      saving: Math.round(kpis.totalKwh * 0.08),
      explanation: 'Investigate the flagged times; the cause is not established by the detector.',
    });
  }

  recs.push({
    id: 'R04', title: 'Enable Smart Metering & Sub-Metering',
    action: 'Deploy IoT sub-meters on HVAC, lighting, and plug loads for granular tracking.',
    impact: 'Illustrative 6% reduction of selected energy', priority: 'Medium', icon: 'IoT',
    saving: Math.round(kpis.totalKwh * 0.06),
    explanation: 'Current data resolution is hourly per building. Sub-metering enables tenant-level attribution and targeted reduction strategies.',
  });

  recs.push({
    id: 'R05', title: 'Solar PV Feasibility Study',
    action: 'Commission rooftop solar assessment for top 2 buildings by energy consumption.',
    impact: 'Illustrative 25% reduction of selected energy', priority: 'Medium', icon: 'PV',
    saving: Math.round(kpis.totalKwh * 0.25),
    explanation: 'Buildings with highest consumption are ideal candidates for distributed generation, reducing both cost and Scope 2 emissions.',
  });

  recs.push({
    id: 'R06', title: 'Occupancy-Based Lighting Control',
    action: 'Install occupancy sensors in low-utilisation areas (meeting rooms, corridors).',
    impact: 'Illustrative 4% reduction of selected energy', priority: 'Low', icon: 'Occ',
    saving: Math.round(kpis.totalKwh * 0.04),
    explanation: 'Verify actual room occupancy and lighting schedules before selecting controls.',
  });

  return recs;
}

function generateInsight(kpis, buildingStats, anomalies, peakHrs) {
  const inefficientBuildings = buildingStats.filter(b => b.cluster === 'Inefficient').map(b => b.name);
  const topBuilding          = buildingStats[0];
  const peakRange            = peakHrs.length ? `${peakHrs[0].hour}:00-${(peakHrs[0].hour + 1) % 24}:00` : 'midday';
  const criticalAnomalies    = anomalies.filter(a => a.severity === 'Critical').length;

  return [
    `Total energy consumption over the selected period is <strong>${(kpis.totalKwh / 1000).toFixed(1)} MWh</strong>, generating <strong>${(kpis.totalCo2 / 1000).toFixed(1)} tCO2</strong>.`,
    `<strong>${topBuilding?.name ?? '--'}</strong> is the largest emitter at ${((topBuilding?.co2 ?? 0) / 1000).toFixed(1)} tCO2 - a priority target for decarbonization initiatives.`,
    inefficientBuildings.length
      ? `<strong>${inefficientBuildings.join(', ')}</strong> are classified as <em>Inefficient</em> and require immediate operational review.`
      : `All buildings are performing within acceptable efficiency thresholds.`,
    `Peak load consistently occurs around <strong>${peakRange}</strong>. Consider reviewing equipment schedules during these hours.`,
    criticalAnomalies
      ? `<strong>${criticalAnomalies} critical anomaly${criticalAnomalies > 1 ? 'ies' : 'y'}</strong> detected - investigate the cause with equipment records.`
      : `No critical anomalies detected in the selected window.`,
    `Recommendation charts show hypothetical reductions of selected energy; equipment-level savings have not been measured.`,
  ];
}

function computeTrend(buildings, buildingIds, dateFrom, dateTo) {
  const span     = dateTo - dateFrom;
  const prevFrom = new Date(dateFrom - span);
  const prevTo   = new Date(dateTo   - span);

  function totals(from, to) {
    let kwh = 0, co2 = 0, count = 0;
    buildingIds.forEach(bid => {
      if (!buildings[bid]) return;
      buildings[bid].series.forEach(pt => {
        const t = new Date(pt.ts);
        if (t >= from && t < to) {
          kwh += pt.actual;
          co2 += pt.co2;
          count++;
        }
      });
    });
    return { kwh, co2, count };
  }

  const curr = totals(dateFrom, dateTo);
  const prev = totals(prevFrom, prevTo);
  function percent(field) {
    return curr.count && prev.count && prev[field] !== 0
      ? +((curr[field] - prev[field]) / prev[field] * 100).toFixed(1)
      : null;
  }
  return { curr: curr.kwh, prev: prev.kwh, pct: percent('kwh'), co2Pct: percent('co2') };
}

// â”€â”€ Export
window.ESGData = {
  BUILDINGS,
  // REMOVED: buildDataset  (used Math.random, seeded generators)
  // ADDED:   fetchDataset  (async, real API)
  fetchDataset,
  getDatasetToken,
  setDatasetToken,
  submitIngestion,
  computeKPIs,
  computeBuildingStats,
  aggregateDaily,
  hourlyHeatmap,
  peakHours,
  filteredAnomalies,
  generateRecommendations,
  generateInsight,
  computeTrend,
};

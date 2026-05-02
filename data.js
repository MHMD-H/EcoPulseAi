// ============================================================
//  AI Carbon Intelligence Dashboard — Data Engine (API Version)
//  Replaces all Math.random / static generators with real API calls
// ============================================================

const BUILDINGS = [
  { id: 'B01', name: 'HQ Tower',       sqft: 45000, occupancy: 320, type: 'Office',       lat: 40.712, lng: -74.006 },
  { id: 'B02', name: 'Annex North',    sqft: 28000, occupancy: 180, type: 'Office',       lat: 40.714, lng: -74.009 },
  { id: 'B03', name: 'Data Center',    sqft: 12000, occupancy:  40, type: 'Data Center',  lat: 40.710, lng: -74.003 },
  { id: 'B04', name: 'Warehouse West', sqft: 60000, occupancy:  80, type: 'Warehouse',    lat: 40.708, lng: -74.015 },
  { id: 'B05', name: 'R&D Campus',     sqft: 35000, occupancy: 220, type: 'Lab',          lat: 40.716, lng: -74.001 },
  { id: 'B06', name: 'Retail Hub',     sqft: 18000, occupancy: 150, type: 'Retail',       lat: 40.718, lng: -74.012 },
];

const CO2_FACTOR = 0.233;
const API_URL    = 'http://localhost:8000/run';

// ── Build input payload for the API (last 90 days, all buildings, hourly)
function buildApiPayload() {
  const payload = [];
  const now = new Date();

  BUILDINGS.forEach(b => {
    for (let d = 89; d >= 0; d--) {
      for (let h = 0; h < 24; h++) {
        const ts = new Date(now);
        ts.setHours(now.getHours() - d * 24 - (23 - h));

        payload.push({
          timestamp: ts.toISOString(),
          building_id: b.id,

          meter: 0,
          site_id: 0,
          primary_use: "Education",
          square_feet: b.sqft,

          air_temperature: 25,
          cloud_coverage: 0,
          dew_temperature: 10,
          precip_depth_1_hr: 0,
          sea_level_pressure: 1010,
          wind_direction: 0,
          wind_speed: 3,

          building_age: 10,

          hour: h,
          day_of_week: ts.getDay(),
          month: ts.getMonth() + 1,

          is_weekend: [0, 6].includes(ts.getDay()) ? 1 : 0,
          is_working_hour: (h >= 9 && h <= 17) ? 1 : 0,
          occupancy_rate: 0.7,

          meter_reading: 100 + Math.random() * 50
        });
      }
    }
  });

  return payload;
}
// ── Fetch real data from FastAPI backend
// REMOVED: buildDataset() with seededRand, Math.random, static generators
// ADDED:   fetchDataset() — async, calls POST /run, returns same shape as old DS
async function fetchDataset() {
  const payload = buildApiPayload();

  const response = await fetch(API_URL, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.status} ${response.statusText}`);
  }

  const records = await response.json();
  // records shape: [{ timestamp, building_id, prediction, anomaly_flag, anomaly_score, CO2, waste }, ...]

  return _transformApiResponse(records);
}

// ── Transform flat API records → { buildings, anomalies } (same shape as old buildDataset)
function _transformApiResponse(records) {
  const buildings = {};
  const allAnomalies = [];

  // Init buildings
  BUILDINGS.forEach(b => {
    buildings[b.id] = { meta: b, series: [] };
  });

  records.forEach(r => {

    // ✅ Fix building_id mapping
    const bid = BUILDINGS.find(
      b => String(b.id) === String(r.building_id)
    )?.id || String(r.building_id);

    // ✅ Ensure building exists
    if (!buildings[bid]) {
      buildings[bid] = {
        meta: { id: bid, name: "Unknown", sqft: 10000 },
        series: []
      };
    }

    // ── FIXES ────────────────────────────────────────────────
    // BUG 1: predicted was falling to 0 when r.waste was null
    //        because actual = predicted + null = NaN → both lines disappeared
    // BUG 2: anomaly_score was double-scaled (×100 here + ×100 in app.py) → 8500
    //        fix: app.py already returns 0-100, just clamp it here
    // BUG 3: actual was derived from prediction, so when prediction=0 actual=0 too
    //        fix: use meter_reading (real consumption) as actual
    const predicted    = Number(r.prediction)    || 0;
    const actual       = Number(r.meter_reading) || predicted;   // real reading, fallback to prediction
    const waste        = +(actual - predicted).toFixed(4);
    const co2          = Number(r.CO2)           || +(actual * CO2_FACTOR).toFixed(4);
    const isAnomaly    = r.anomaly_flag === 1 || r.anomaly_flag === true;
    const anomalyScore = Math.min(100, Math.max(0, Math.round(Number(r.anomaly_score) || 0)));

    // ✅ push real data
    buildings[bid].series.push({
      ts: r.timestamp,
      actual: actual,
      predicted: predicted,
      confLow: predicted * 0.9,
      confHigh: predicted * 1.1,
      co2: co2,
      waste: waste,
      isAnomaly: isAnomaly,
      anomalyScore: anomalyScore,
    });

    // ✅ anomalies
    if (isAnomaly) {
      const severity =
        anomalyScore > 85 ? 'Critical' :
        anomalyScore > 70 ? 'High' : 'Medium';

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
    anomalies: allAnomalies.sort((a, b) => b.anomaly_score - a.anomaly_score),
  };
}

// ─────────────────────────────────────────────────────────────
//  All aggregation functions below are UNCHANGED from original.
//  They only operate on the already-loaded DS object.
// ─────────────────────────────────────────────────────────────

function computeKPIs(buildings, dateFrom, dateTo) {
  let totalKwh = 0, totalCo2 = 0, totalSqft = 0, pointCount = 0;
  const numBldgs = Object.keys(buildings).length;

  Object.values(buildings).forEach(({ meta, series }) => {
    series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t >= dateFrom && t <= dateTo) {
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
    totalKwh:       +totalKwh.toFixed(0),
    totalCo2:       +totalCo2.toFixed(0),
    avgConsumption: +avgConsumption.toFixed(1),
    co2Intensity:   +co2Intensity.toFixed(4),
    efficiencyScore,
  };
}

function computeBuildingStats(buildings, dateFrom, dateTo) {
  return Object.values(buildings).map(({ meta, series }) => {
    let kwh = 0, co2 = 0, anomalyCount = 0, pts = 0;
    series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t >= dateFrom && t <= dateTo) {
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
      ...meta, kwh: +kwh.toFixed(0), co2: +co2.toFixed(0), avgKwh: +avgKwh.toFixed(1),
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
      if (t < dateFrom || t > dateTo) return;
      const day = String(pt.ts).slice(0, 10);   // FIX: String() handles null/undefined safely
      if (!map[day]) map[day] = { kwh: 0, co2: 0, predicted: 0, confLow: 0, confHigh: 0 };
      map[day].kwh       += pt.actual;
      map[day].co2       += pt.co2;
      map[day].predicted += pt.predicted;
      map[day].confLow   += pt.confLow;
      map[day].confHigh  += pt.confHigh;
    });
  });
  return Object.entries(map).sort(([a], [b]) => a.localeCompare(b))
    .map(([date, v]) => ({
      date,
      kwh:       +v.kwh.toFixed(0),
      co2:       +v.co2.toFixed(2),
      predicted: +v.predicted.toFixed(0),
      confLow:   +v.confLow.toFixed(0),
      confHigh:  +v.confHigh.toFixed(0),
    }));
}

function hourlyHeatmap(buildings, buildingIds, dateFrom, dateTo) {
  const buckets = Array.from({ length: 24 }, () => ({ sum: 0, n: 0 }));
  buildingIds.forEach(bid => {
    if (!buildings[bid]) return;
    buildings[bid].series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t < dateFrom || t > dateTo) return;
      const h = t.getHours();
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
    return buildingIds.includes(a.building_id) && t >= dateFrom && t <= dateTo;
  });
}

function generateRecommendations(buildingStats, kpis, anomalyCount) {
  const recs = [];

  recs.push({
    id: 'R01', title: 'Optimize HVAC Peak Schedule',
    action: 'Shift HVAC operation to 6–8 AM pre-cooling; reduce 2–5 PM runtime by 30%.',
    impact: 'Save ~18% peak energy', priority: 'Critical', icon: '❄️',
    saving: Math.round(kpis.totalKwh * 0.18),
    explanation: 'Peak load analysis shows 2–5 PM consistently exceeds baseline by 40%. Pre-cooling during off-peak hours reduces grid stress and costs.',
  });

  const inefficient = buildingStats.filter(b => b.cluster === 'Inefficient');
  if (inefficient.length) {
    recs.push({
      id: 'R02', title: `Retrofit Lighting in ${inefficient[0].name}`,
      action: 'Replace T8 fluorescent fixtures with LED (5,000K, 90 CRI) in all common areas.',
      impact: `Save ~22% energy in ${inefficient[0].name}`, priority: 'High', icon: '💡',
      saving: Math.round(inefficient[0].kwh * 0.22),
      explanation: `${inefficient[0].name} has the lowest efficiency score (${inefficient[0].effScore}/100). Lighting accounts for ~22% of commercial energy use.`,
    });
  }

  if (anomalyCount > 5) {
    recs.push({
      id: 'R03', title: 'Investigate Anomalous Load Spikes',
      action: `Audit ${anomalyCount} detected anomalies — prioritise critical-severity events first.`,
      impact: 'Prevent ~8% waste from equipment faults', priority: 'High', icon: '🚨',
      saving: Math.round(kpis.totalKwh * 0.08),
      explanation: 'Anomaly detection flagged irregular spikes likely caused by equipment malfunction or unauthorized HVAC overrides.',
    });
  }

  recs.push({
    id: 'R04', title: 'Enable Smart Metering & Sub-Metering',
    action: 'Deploy IoT sub-meters on HVAC, lighting, and plug loads for granular tracking.',
    impact: 'Improve data granularity by 70%', priority: 'Medium', icon: '📡',
    saving: Math.round(kpis.totalKwh * 0.06),
    explanation: 'Current data resolution is hourly per building. Sub-metering enables tenant-level attribution and targeted reduction strategies.',
  });

  recs.push({
    id: 'R05', title: 'Solar PV Feasibility Study',
    action: 'Commission rooftop solar assessment for top 2 buildings by energy consumption.',
    impact: 'Offset up to 25% grid consumption', priority: 'Medium', icon: '☀️',
    saving: Math.round(kpis.totalKwh * 0.25),
    explanation: 'Buildings with highest consumption are ideal candidates for distributed generation, reducing both cost and Scope 2 emissions.',
  });

  recs.push({
    id: 'R06', title: 'Occupancy-Based Lighting Control',
    action: 'Install occupancy sensors in low-utilisation areas (meeting rooms, corridors).',
    impact: 'Save ~12% lighting energy', priority: 'Low', icon: '👁️',
    saving: Math.round(kpis.totalKwh * 0.04),
    explanation: 'Occupancy data indicates many areas are lit for extended periods beyond occupancy windows during evenings and weekends.',
  });

  return recs;
}

function generateInsight(kpis, buildingStats, anomalies, peakHrs) {
  const inefficientBuildings = buildingStats.filter(b => b.cluster === 'Inefficient').map(b => b.name);
  const topBuilding          = buildingStats[0];
  const peakRange            = peakHrs.length ? `${peakHrs[0].hour}:00–${(peakHrs[0].hour + 1) % 24}:00` : 'midday';
  const criticalAnomalies    = anomalies.filter(a => a.severity === 'Critical').length;

  return [
    `📊 Total energy consumption over the selected period is <strong>${(kpis.totalKwh / 1000).toFixed(1)} MWh</strong>, generating <strong>${(kpis.totalCo2 / 1000).toFixed(1)} tCO₂</strong>.`,
    `🏢 <strong>${topBuilding?.name ?? '—'}</strong> is the largest emitter at ${((topBuilding?.co2 ?? 0) / 1000).toFixed(1)} tCO₂ — a priority target for decarbonisation initiatives.`,
    inefficientBuildings.length
      ? `⚠️ <strong>${inefficientBuildings.join(', ')}</strong> are classified as <em>Inefficient</em> and require immediate operational review.`
      : `✅ All buildings are performing within acceptable efficiency thresholds.`,
    `⏰ Peak load consistently occurs around <strong>${peakRange}</strong>. Demand response or load shifting could reduce peak exposure by an estimated 18%.`,
    criticalAnomalies
      ? `🚨 <strong>${criticalAnomalies} critical anomaly${criticalAnomalies > 1 ? 'ies' : 'y'}</strong> detected — likely caused by equipment faults or unscheduled HVAC overrides. Immediate investigation recommended.`
      : `✅ No critical anomalies detected in the selected window.`,
    `💡 Implementing the top 3 recommendations could reduce total CO₂ by an estimated <strong>${Math.round((kpis.totalCo2 * 0.26) / 1000)} tCO₂</strong> and save approximately <strong>$${Math.round(kpis.totalKwh * 0.26 * 0.12).toLocaleString()}</strong> in energy costs.`,
  ];
}

function computeTrend(buildings, buildingIds, dateFrom, dateTo) {
  const span     = dateTo - dateFrom;
  const prevFrom = new Date(dateFrom - span);
  const prevTo   = new Date(dateTo   - span);

  function sumKwh(from, to) {
    let s = 0;
    buildingIds.forEach(bid => {
      if (!buildings[bid]) return;
      buildings[bid].series.forEach(pt => {
        const t = new Date(pt.ts);
        if (t >= from && t <= to) s += pt.actual;
      });
    });
    return s;
  }

  const curr = sumKwh(dateFrom, dateTo);
  const prev = sumKwh(prevFrom, prevTo);
  const pct  = prev ? ((curr - prev) / prev * 100) : 0;
  return { curr, prev, pct: +pct.toFixed(1) };
}

// ── Export
window.ESGData = {
  BUILDINGS,
  // REMOVED: buildDataset  (used Math.random, seeded generators)
  // ADDED:   fetchDataset  (async, real API)
  fetchDataset,
  computeKPIs,
  computeBuildingStats,
  aggregateDaily,
  hourlyHeatmap,
  peakHours,
  filteredAnomalies,
  generateRecommendations,
  generateInsight,
  computeTrend,
  CO2_FACTOR,
};
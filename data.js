
// ============================================================
//  AI Carbon Intelligence Dashboard — Data Engine
//  Generates realistic synthetic ESG / energy data
// ============================================================

const BUILDINGS = [
  { id: 'B01', name: 'HQ Tower',       sqft: 45000, occupancy: 320, type: 'Office',       lat: 40.712, lng: -74.006 },
  { id: 'B02', name: 'Annex North',    sqft: 28000, occupancy: 180, type: 'Office',       lat: 40.714, lng: -74.009 },
  { id: 'B03', name: 'Data Center',    sqft: 12000, occupancy:  40, type: 'Data Center',  lat: 40.710, lng: -74.003 },
  { id: 'B04', name: 'Warehouse West', sqft: 60000, occupancy:  80, type: 'Warehouse',    lat: 40.708, lng: -74.015 },
  { id: 'B05', name: 'R&D Campus',     sqft: 35000, occupancy: 220, type: 'Lab',          lat: 40.716, lng: -74.001 },
  { id: 'B06', name: 'Retail Hub',     sqft: 18000, occupancy: 150, type: 'Retail',       lat: 40.718, lng: -74.012 },
];

const CO2_FACTOR = 0.233;   // kg CO₂ per kWh (grid average)
const DAYS       = 90;      // 90-day window
const NOW        = new Date('2026-04-22T22:00:00+02:00');

// Energy intensity multiplier per building type
// Data Centers & Labs are power-hungry; Warehouses are efficient per sqft
const TYPE_MULT = {
  'Office':      1.00,
  'Data Center': 2.50,
  'Warehouse':   0.50,
  'Lab':         1.80,
  'Retail':      1.20,
};

// ── Seeded pseudo-random (deterministic)
function seededRand(seed) {
  let s = seed;
  return function () {
    s = (s * 16807 + 0) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

// ── Generate hourly time series for one building
function generateTimeSeries(building, seed) {
  const rand = seededRand(seed);
  const data = [];
  const typeMult = TYPE_MULT[building.type] || 1.0;
  const baseLoad = (building.sqft * 0.018 + building.occupancy * 0.9) * typeMult;
  const anomalies = [];

  for (let d = DAYS - 1; d >= 0; d--) {
    for (let h = 0; h < 24; h++) {
      const ts = new Date(NOW);
      ts.setHours(NOW.getHours() - d * 24 - (23 - h));

      const dow      = ts.getDay();
      const isWeekend = dow === 0 || dow === 6;
      const hourFactor = isWeekend
        ? [0.4,0.35,0.33,0.32,0.34,0.39,0.5,0.6,0.65,0.68,0.7,0.71,0.7,0.69,0.68,0.67,0.65,0.6,0.55,0.5,0.48,0.46,0.44,0.42][h]
        : [0.45,0.4,0.38,0.37,0.39,0.44,0.6,0.8,0.95,1.0,1.02,1.01,0.98,1.0,1.02,1.0,0.97,0.88,0.75,0.65,0.58,0.53,0.50,0.47][h];

      const tempEffect = 1 + 0.08 * Math.sin((d / 30) * Math.PI);
      const noise      = 0.92 + rand() * 0.16;
      let   actual     = baseLoad * hourFactor * tempEffect * noise;

      // Inject anomaly (2% chance)
      let isAnomaly = false;
      let anomalyScore = 0;
      if (rand() < 0.02) {
        const spike = 1.5 + rand() * 1.2;
        actual *= spike;
        isAnomaly = true;
        anomalyScore = Math.round(60 + rand() * 39);
        anomalies.push({ ts: ts.toISOString(), building_id: building.id, anomaly_score: anomalyScore, value: actual, severity: anomalyScore > 85 ? 'Critical' : anomalyScore > 70 ? 'High' : 'Medium' });
      }

      const predicted  = baseLoad * hourFactor * tempEffect;
      const confidence = predicted * 0.12;
      const co2        = actual * CO2_FACTOR;

      data.push({
        ts: ts.toISOString(),
        actual: +actual.toFixed(1),
        predicted: +predicted.toFixed(1),
        confLow:   +(predicted - confidence).toFixed(1),
        confHigh:  +(predicted + confidence).toFixed(1),
        co2:       +co2.toFixed(2),
        isAnomaly,
        anomalyScore,
      });
    }
  }
  return { data, anomalies };
}

// ── Build full dataset
function buildDataset() {
  if (typeof window.INJECTED_BUILDINGS !== 'undefined') {
    const buildings = {};
    window.INJECTED_BUILDINGS.forEach(b => {
      buildings[b.id] = { meta: b, series: b.series };
    });
    const allAnomalies = [];
    window.INJECTED_BUILDINGS.forEach(b => {
      b.series.forEach(pt => {
        if (pt.isAnomaly) {
          allAnomalies.push({
            ts: pt.ts,
            building_id: b.id,
            anomaly_score: Math.round(60 + Math.random() * 39),
            severity: 'High'
          });
        }
      });
    });
    return { buildings, anomalies: allAnomalies };
  }}

// ── KPI aggregation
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

  const avgConsumption = pointCount ? totalKwh / pointCount : 0;
  // Raw intensity (total CO₂ / total sqft) — used as display metric only
  const co2Intensity   = totalSqft ? totalCo2 / totalSqft : 0;

  // Efficiency score: normalize CO₂ by hours-per-building and avg sqft
  // Formula: avg(CO₂ per hour per sqft) across the fleet
  // hoursPerBldg = pointCount / numBldgs; avgSqft = totalSqft / numBldgs
  // → simplifies to: totalCo2 * numBldgs / pointCount / totalSqft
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

// ── Building-level aggregation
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
    const avgKwh = pts ? kwh / pts : 0;
    // Raw CO₂ / sqft (for display)
    const co2Intensity = meta.sqft ? co2 / meta.sqft : 0;
    // Hour-normalised intensity: CO₂ per operating-hour per sqft → comparable across buildings
    const co2PerHourPerSqft = (pts && meta.sqft) ? co2 / pts / meta.sqft : 0;
    const effScore = Math.max(0, Math.min(100, Math.round(100 - co2PerHourPerSqft * 7000)));
    const cluster  = effScore >= 70 ? 'Efficient' : effScore >= 45 ? 'Normal' : 'Inefficient';
    return { ...meta, kwh: +kwh.toFixed(0), co2: +co2.toFixed(0), avgKwh: +avgKwh.toFixed(1),
             co2Intensity: +co2Intensity.toFixed(4), co2PerHourPerSqft: +co2PerHourPerSqft.toFixed(6),
             effScore, cluster, anomalyCount };
  }).sort((a, b) => b.co2 - a.co2);
}

// ── Daily aggregation (for trend charts)
function aggregateDaily(buildings, buildingIds, dateFrom, dateTo) {
  const map = {};
  buildingIds.forEach(bid => {
    const { series } = buildings[bid];
    series.forEach(pt => {
      const t = new Date(pt.ts);
      if (t < dateFrom || t > dateTo) return;
      const day = pt.ts.slice(0, 10);
      if (!map[day]) map[day] = { kwh: 0, co2: 0, predicted: 0, confLow: 0, confHigh: 0 };
      map[day].kwh       += pt.actual;
      map[day].co2       += pt.co2;
      map[day].predicted += pt.predicted;
      map[day].confLow   += pt.confLow;
      map[day].confHigh  += pt.confHigh;
    });
  });
  return Object.entries(map).sort(([a],[b]) => a.localeCompare(b))
    .map(([date, v]) => ({ date, kwh: +v.kwh.toFixed(0), co2: +v.co2.toFixed(2), predicted: +v.predicted.toFixed(0), confLow: +v.confLow.toFixed(0), confHigh: +v.confHigh.toFixed(0) }));
}

// ── Hourly heatmap (avg per hour-of-day)
function hourlyHeatmap(buildings, buildingIds, dateFrom, dateTo) {
  const buckets = Array.from({length: 24}, () => ({ sum: 0, n: 0 }));
  buildingIds.forEach(bid => {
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

// ── Peak hours
function peakHours(heatmap) {
  return [...heatmap].sort((a,b) => b.avg - a.avg).slice(0, 3);
}

// ── Anomaly list (filtered)
function filteredAnomalies(allAnomalies, buildingIds, dateFrom, dateTo) {
  return allAnomalies.filter(a => {
    const t = new Date(a.ts);
    return buildingIds.includes(a.building_id) && t >= dateFrom && t <= dateTo;
  });
}

// ── Smart Recommendations Engine
function generateRecommendations(buildingStats, kpis, anomalyCount) {
  const recs = [];

  // Always relevant
  recs.push({
    id: 'R01', title: 'Optimize HVAC Peak Schedule',
    action: 'Shift HVAC operation to 6–8 AM pre-cooling; reduce 2–5 PM runtime by 30%.',
    impact: 'Save ~18% peak energy',
    priority: 'Critical',
    icon: '❄️',
    saving: Math.round(kpis.totalKwh * 0.18),
    explanation: 'Peak load analysis shows 2–5 PM consistently exceeds baseline by 40%. Pre-cooling during off-peak hours reduces grid stress and costs.'
  });

  const inefficient = buildingStats.filter(b => b.cluster === 'Inefficient');
  if (inefficient.length) {
    recs.push({
      id: 'R02', title: `Retrofit Lighting in ${inefficient[0].name}`,
      action: 'Replace T8 fluorescent fixtures with LED (5,000K, 90 CRI) in all common areas.',
      impact: `Save ~22% energy in ${inefficient[0].name}`,
      priority: 'High',
      icon: '💡',
      saving: Math.round(inefficient[0].kwh * 0.22),
      explanation: `${inefficient[0].name} has the lowest efficiency score (${inefficient[0].effScore}/100). Lighting accounts for ~22% of commercial energy use.`
    });
  }

  if (anomalyCount > 5) {
    recs.push({
      id: 'R03', title: 'Investigate Anomalous Load Spikes',
      action: `Audit ${anomalyCount} detected anomalies — prioritise critical-severity events first.`,
      impact: 'Prevent ~8% waste from equipment faults',
      priority: 'High',
      icon: '🚨',
      saving: Math.round(kpis.totalKwh * 0.08),
      explanation: 'Anomaly detection flagged irregular spikes likely caused by equipment malfunction or unauthorized HVAC overrides.'
    });
  }

  recs.push({
    id: 'R04', title: 'Enable Smart Metering & Sub-Metering',
    action: 'Deploy IoT sub-meters on HVAC, lighting, and plug loads for granular tracking.',
    impact: 'Improve data granularity by 70%',
    priority: 'Medium',
    icon: '📡',
    saving: Math.round(kpis.totalKwh * 0.06),
    explanation: 'Current data resolution is hourly per building. Sub-metering enables tenant-level attribution and targeted reduction strategies.'
  });

  recs.push({
    id: 'R05', title: 'Solar PV Feasibility Study',
    action: 'Commission rooftop solar assessment for top 2 buildings by energy consumption.',
    impact: 'Offset up to 25% grid consumption',
    priority: 'Medium',
    icon: '☀️',
    saving: Math.round(kpis.totalKwh * 0.25),
    explanation: 'Buildings with highest consumption are ideal candidates for distributed generation, reducing both cost and Scope 2 emissions.'
  });

  recs.push({
    id: 'R06', title: 'Occupancy-Based Lighting Control',
    action: 'Install occupancy sensors in low-utilisation areas (meeting rooms, corridors).',
    impact: 'Save ~12% lighting energy',
    priority: 'Low',
    icon: '👁️',
    saving: Math.round(kpis.totalKwh * 0.04),
    explanation: 'Occupancy data indicates many areas are lit for extended periods beyond occupancy windows during evenings and weekends.'
  });

  return recs;
}

// ── AI Insight Generator
function generateInsight(kpis, buildingStats, anomalies, peakHrs) {
  const inefficientBuildings = buildingStats.filter(b => b.cluster === 'Inefficient').map(b => b.name);
  const topBuilding = buildingStats[0];
  const peakRange   = peakHrs.length ? `${peakHrs[0].hour}:00–${(peakHrs[0].hour+1)%24}:00` : 'midday';
  const criticalAnomalies = anomalies.filter(a => a.severity === 'Critical').length;

  return [
    `📊 Total energy consumption over the selected period is <strong>${(kpis.totalKwh/1000).toFixed(1)} MWh</strong>, generating <strong>${(kpis.totalCo2/1000).toFixed(1)} tCO₂</strong>.`,
    `🏢 <strong>${topBuilding.name}</strong> is the largest emitter at ${(topBuilding.co2/1000).toFixed(1)} tCO₂ — a priority target for decarbonisation initiatives.`,
    inefficientBuildings.length ? `⚠️ <strong>${inefficientBuildings.join(', ')}</strong> are classified as <em>Inefficient</em> and require immediate operational review.` : `✅ All buildings are performing within acceptable efficiency thresholds.`,
    `⏰ Peak load consistently occurs around <strong>${peakRange}</strong>. Demand response or load shifting could reduce peak exposure by an estimated 18%.`,
    criticalAnomalies ? `🚨 <strong>${criticalAnomalies} critical anomaly${criticalAnomalies > 1 ? 'ies' : 'y'}</strong> detected — likely caused by equipment faults or unscheduled HVAC overrides. Immediate investigation recommended.` : `✅ No critical anomalies detected in the selected window.`,
    `💡 Implementing the top 3 recommendations could reduce total CO₂ by an estimated <strong>${Math.round((kpis.totalCo2 * 0.26)/1000)} tCO₂</strong> and save approximately <strong>$${Math.round(kpis.totalKwh * 0.26 * 0.12).toLocaleString()}</strong> in energy costs.`
  ];
}

// ── Trend delta (vs previous equal period)
function computeTrend(buildings, buildingIds, dateFrom, dateTo) {
  const span = dateTo - dateFrom;
  const prevFrom = new Date(dateFrom - span);
  const prevTo   = new Date(dateTo   - span);

  function sumKwh(from, to) {
    let s = 0;
    buildingIds.forEach(bid => {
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
  buildDataset,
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

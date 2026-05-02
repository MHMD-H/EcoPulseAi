// app.js

import { fetchEnergyData } from "./data.js";
import { drawTimeSeries } from "./charts.js";

let globalData = [];

window.addEventListener("DOMContentLoaded", () => {
  init();
});

function init() {
  globalData = fetchEnergyData();

  renderAll(globalData);

  // زر Refresh
  document.getElementById("refreshBtn").onclick = () => {
    globalData = fetchEnergyData();
    renderAll(globalData);
    showToast("Data refreshed");
  };

  // فلتر المباني
  document.getElementById("buildingFilter").addEventListener("change", () => {
    const filtered = filterBuildings(globalData);
    renderAll(filtered);
  });
}

function renderAll(data) {
  renderKPIs(data);
  drawTimeSeries(data);
}

// ─────────────────────────
// KPI
// ─────────────────────────
function renderKPIs(data) {
  const totalEnergy = data.reduce((s, d) => s + d.energy, 0);
  const totalCo2 = data.reduce((s, d) => s + d.co2, 0);
  const avg = totalEnergy / data.length;

  setValue("kpiEnergy", totalEnergy);
  setValue("kpiCo2", totalCo2);
  setValue("kpiAvg", avg, 2);

  document.querySelector("#kpiIntensity .kpi-value").textContent = (totalCo2 / 1000).toFixed(2);
  document.querySelector("#kpiEffScore .kpi-value").textContent = Math.floor(70 + Math.random() * 20);
  document.querySelector("#kpiAnomalies .kpi-value").textContent = Math.floor(Math.random() * 10);
}

function setValue(id, value, fixed = 0) {
  document.querySelector(`#${id} .kpi-value`).textContent =
    Number(value).toFixed(fixed).toLocaleString();
}

// ─────────────────────────
// Filters
// ─────────────────────────
function filterBuildings(data) {
  const selected = Array.from(
    document.getElementById("buildingFilter").selectedOptions
  ).map(o => o.value);

  return data.filter(d => selected.includes(d.building));
}

// ─────────────────────────
// Toast
// ─────────────────────────
function showToast(msg) {
  const toast = document.getElementById("toast");
  toast.textContent = msg;
  toast.classList.add("show");

  setTimeout(() => toast.classList.remove("show"), 2000);
}
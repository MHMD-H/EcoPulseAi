// charts.js

export function drawTimeSeries(data) {
  const ctx = document.getElementById("timeSeriesChart");

  const grouped = {};

  data.forEach(d => {
    if (!grouped[d.timestamp]) grouped[d.timestamp] = 0;
    grouped[d.timestamp] += d.energy;
  });

  const labels = Object.keys(grouped);
  const values = Object.values(grouped);

  new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Energy Consumption",
          data: values,
          tension: 0.3,
          fill: false,
          borderWidth: 2
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false }
      }
    }
  });
}// charts.js

export function drawTimeSeries(data) {
  const ctx = document.getElementById("timeSeriesChart");

  const grouped = {};

  data.forEach(d => {
    if (!grouped[d.timestamp]) grouped[d.timestamp] = 0;
    grouped[d.timestamp] += d.energy;
  });

  const labels = Object.keys(grouped);
  const values = Object.values(grouped);

  new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Energy Consumption",
          data: values,
          tension: 0.3,
          fill: false,
          borderWidth: 2
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false }
      }
    }
  });
}
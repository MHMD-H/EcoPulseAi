// data.js

export function fetchEnergyData() {
  const buildings = ["B01", "B02", "B03", "B04", "B05", "B06"];
  const data = [];

  const start = new Date();
  start.setDate(start.getDate() - 30);

  for (let i = 0; i < 30; i++) {
    const date = new Date(start);
    date.setDate(start.getDate() + i);

    buildings.forEach(b => {
      const energy = Math.floor(800 + Math.random() * 800);
      const co2 = energy * 0.5;

      data.push({
        timestamp: date.toISOString().slice(0, 10),
        building: b,
        energy,
        co2
      });
    });
  }

  return data;
}
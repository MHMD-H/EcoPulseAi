// Customer import controls; the published demo remains the initial selection.
(function () {
  'use strict';

  const kinds = {readings:'readingsUpload', buildings:'buildingsUpload', weather:'weatherUpload'};
  const buildingFields = ['primary_use','square_feet','building_age','site_id'];
  const weatherFields = ['air_temperature','cloud_coverage','dew_temperature','precip_depth_1_hr',
    'sea_level_pressure','wind_direction','wind_speed'];
  const flags = weatherFields.filter(field => field !== 'precip_depth_1_hr').map(field => field + '_missing');
  const fields = {
    readings:['building_id','meter','timestamp','meter_reading','occupancy_rate',...buildingFields,...weatherFields,...flags],
    buildings:['building_id',...buildingFields],
    weather:['building_id','timestamp',...weatherFields,...flags]
  };

  function setup(switchDataset) {
    const previewButton = document.getElementById('previewUpload');
    const commitButton = document.getElementById('commitUpload');
    const resetButton = document.getElementById('resetDataset');
    const mappingBox = document.getElementById('ingestionMapping');
    const status = document.getElementById('ingestionStatus');
    const inputs = Object.fromEntries(Object.entries(kinds).map(([kind,id]) => [kind,document.getElementById(id)]));
    if (!previewButton || !commitButton || !resetButton || !status) return;

    let lastUpload = null;
    let mapping = {};
    let busy = false;
    let valid = false;

    function controls() {
      previewButton.disabled = busy || !inputs.readings.files.length;
      commitButton.disabled = busy || !valid;
      resetButton.disabled = busy;
      Object.values(inputs).forEach(input => { input.disabled = busy; });
      mappingBox.querySelectorAll('select').forEach(select => { select.disabled = busy; });
    }

    function changed() {
      valid = false;
      lastUpload = null;
      mapping = {};
      mappingBox.replaceChildren();
      status.textContent = '';
      controls();
    }
    Object.values(inputs).forEach(input => input.addEventListener('change', changed));

    function showMappings(result) {
      mappingBox.replaceChildren();
      for (const kind of Object.keys(fields)) {
        const resolved = result.mappings[kind] || {};
        const ignored = result.ignored_columns[kind] || [];
        const headers = [...Object.keys(resolved), ...ignored];
        if (!headers.length) continue;
        mapping[kind] = Object.create(null);
        for (const header of headers) {
          const label = document.createElement('label');
          label.textContent = kind + ': ' + header;
          const select = document.createElement('select');
          select.append(new Option('Ignore column',''));
          fields[kind].forEach(field => select.append(new Option(field,field)));
          select.value = resolved[header] || '';
          mapping[kind][header] = select.value;
          select.addEventListener('change', () => {
            mapping[kind][header] = select.value;
            valid = false;
            status.textContent = 'Mapping changed. Preview again before importing.';
            controls();
          });
          label.append(select);
          mappingBox.append(label);
        }
      }
    }

    previewButton.addEventListener('click', async () => {
      if (busy) return;
      busy = true;
      valid = false;
      controls();
      status.textContent = 'Checking columns and data quality...';
      try {
        const upload = { mappings: mapping };
        const total = Object.values(inputs).reduce((sum,input)=>sum+(input.files[0]?.size || 0),0);
        if (total > 8 * 1024 * 1024) throw new Error('Files exceed the 8 MiB request limit.');
        for (const [kind,input] of Object.entries(inputs)) {
          if (input.files[0]) upload[kind + '_csv'] = await input.files[0].text();
        }
        const result = await window.ESGData.submitIngestion('preview',upload);
        lastUpload = upload;
        showMappings(result);
        valid = result.valid;
        const lines = result.valid
          ? [result.record_count + ' readings, ' + result.building_count + ' buildings, ' + result.meter_count + ' meters. Ready to import.']
          : ['Correct the data or column mapping before importing.', ...(result.missing_fields || []).map(field => 'Missing: ' + field), ...result.errors];
        status.textContent = [...lines, ...result.warnings].join('\n');
      } catch (error) {
        status.textContent = error.message;
      } finally {
        busy = false;
        controls();
      }
    });

    commitButton.addEventListener('click', async () => {
      if (busy || !valid || !lastUpload) return;
      busy = true;
      controls();
      status.textContent = 'Importing and running the trained models...';
      try {
        const receipt = await window.ESGData.submitIngestion('commit', lastUpload);
        await switchDataset(receipt.dataset_token);
        valid = false;
        status.textContent = 'Customer data loaded: ' + receipt.record_count + ' readings.\n' + receipt.warnings.join('\n');
      } catch (error) {
        status.textContent = error.message + ' Current dashboard selection retained.';
      } finally {
        busy = false;
        controls();
      }
    });

    resetButton.addEventListener('click', async () => {
      if (busy) return;
      busy = true;
      controls();
      try {
        await switchDataset(null);
        status.textContent = 'Showing the historical demo.';
      } catch (error) {
        status.textContent = error.message;
      } finally {
        busy = false;
        controls();
      }
    });
    controls();
  }

  window.CustomerIngestion = { setup };
})();

# Phase 1 — Urgent Fixes

Read [agent.md](agent.md) before editing. Phase 1 paths below refer to the original implementation; executable regression commands now use the Phase 2 locations. This phase covers the nine urgent defects in [section 2 of the review](docs/CarbonWise-Portfolio-Review-AR.md). Keep each item open until its regression tests pass.

## Installed skills

| Skill | When to use it | Local instructions |
| --- | --- | --- |
| `tdd` | Every fix. Reproduce one failure, fix it, then check adjacent behavior. | `~/.agents/skills/tdd/SKILL.md` |
| `fastapi` | API inputs, response fields, status codes and failure handling in P0-01, 02, 03, 05, 06, 07 and 08. | `~/.agents/skills/fastapi/SKILL.md` |
| `webapp-testing` | Browser checks for P0-04, 05, 07, 08 and 09, and any other change visible in the dashboard. | `~/.agents/skills/webapp-testing/SKILL.md` |

## Defects and acceptance tests

### P0-01 — Preserve meter identity

- [x] Fix both merges in [app.py](app.py). Two readings for building 194 at the same time on different meters produced 16 rows. Carry meter identity through prediction, anomaly detection and the response. Preserve a unique row key or validate one-to-one alignment.
- [x] Test that two meters return exactly two correctly matched readings even when intermediate results are reordered. Verify totals and handle duplicate input keys explicitly without multiplying rows.

**Verification** — app.py, predict.py. Red: duplicate rows. Green: two rows, reversed service output, duplicate 422; passed.

```powershell
@'
import pandas as pd
from fastapi.testclient import TestClient
from unittest.mock import patch
import app
rows=pd.read_csv('data/processed/DataDetox100%.csv',nrows=2)
rows=rows.iloc[[0,0]].reset_index(drop=True)
rows['meter']=[0,1];rows['meter_reading']=[10.,20.]
r=TestClient(app.app).post('/run',json=rows.to_dict('records'))
assert r.status_code==200 and len(r.json())==2, r.text[:300]
assert {x['meter']:x['meter_reading'] for x in r.json()}=={0:10,1:20}
with patch('backend.services.predict',side_effect=lambda d: __import__('ml.predict', fromlist=['predict']).predict(d).iloc[::-1]),patch('backend.services.detect_anomalies',side_effect=lambda d: __import__('ml.anomaly_detection', fromlist=['detect_anomalies']).detect_anomalies(d).iloc[::-1]):
 r=TestClient(app.app).post('/run',json=rows.to_dict('records'))
 assert {x['meter']:x['meter_reading'] for x in r.json()}=={0:10,1:20}
assert TestClient(app.app).post('/run',json=[rows.iloc[0].to_dict()]*2).status_code==422
print('P0-01 PASS')
'@ | python -B -
```

### P0-02 — Remove target leakage

- [x] Remove the current batch's median residual correction in [predict.py](ml/predict.py). Allow forecasting without the target reading. Keep actual readings separate for retrospective comparisons in [app.py](app.py).
- [x] Hold history fixed. Change or omit the target and change later readings. The same timestamp must receive the same forecast in all cases, including a single-row request.

**Verification** — predict.py. Red: target change changed forecast. Green: target and future changes, omitted target and singleton pass (floating-point tolerance 1e-10).

```powershell
@'
import pandas as pd,numpy as np
from ml.predict import predict
d=pd.read_json('data/samples/sample_real.json').iloc[:3].copy()
a=predict(d.copy()).prediction.iloc[0]
d.loc[d.index[0],'meter_reading']=999999
assert np.isclose(predict(d.copy()).prediction.iloc[0],a,rtol=1e-10,atol=1e-10)
d.loc[d.index[1:],'meter_reading']=999999
assert np.isclose(predict(d.copy()).prediction.iloc[0],a,rtol=1e-10,atol=1e-10)
assert np.isclose(predict(d.iloc[:1].drop(columns='meter_reading')).prediction.iloc[0],a,rtol=1e-10,atol=1e-10)
print('P0-02 PASS')
'@ | python -B -
```

### P0-03 — Match training and serving features

- [x] Reuse existing feature logic in [raw_data.py](ml/raw_data.py) and [predict.py](ml/predict.py). The sample-shaped input lacks 15 of 38 features. Build lags, rolling statistics, missingness flags and interactions consistently. Use only earlier readings for the same building and meter. Stop silently filling absent required features with zero.
- [x] Compare feature names, order and values for the same historical instant in both paths. Test mixed meters, a missing hour and insufficient history. Verify an explicit unavailable result or documented fallback when history is insufficient.

**Verification** — raw_data.py, predict.py. Red: nine expected features were absent. Green: matching feature vectors; exact hourly gaps, meter isolation, missing metadata pass. Missing lag/window history uses the training convention of zero; other absent features are rejected.

```powershell
@'
import sys
sys.stdout.reconfigure(encoding='utf8')
import pandas as pd,numpy as np
from ml.raw_data import feature_engineering
from ml.predict import create_features,validate,predict,model
d=pd.read_json('data/samples/sample_real.json').iloc[:30].copy()
base=d.drop(columns=[c for c in d if c.startswith(('lag_','rolling_')) or c.endswith(('_sin','_cos')) or c in ['temp_x_occupancy','sqft_x_occupancy','age_x_meter','humidity_x_temperature']])
base=base.iloc[[0,1,3,4,5]].copy()
other=base.copy();other['meter']=1;other['meter_reading']=1000
base=pd.concat([base,other],ignore_index=True)
base=validate(base)
from ml.model_pipeline import prepare_features
training=prepare_features(base.copy()).sort_values(['meter','timestamp']).reset_index(drop=True)
serving=create_features(base.copy()).sort_values(['meter','timestamp']).reset_index(drop=True)
assert np.allclose(training[model.feature_names_in_].select_dtypes('number'),serving[model.feature_names_in_].select_dtypes('number'),equal_nan=True)
assert serving.loc[2,'lag_1']==0 and serving.loc[7,'lag_1']==0
assert serving.loc[6,'lag_1']==1000 and serving.loc[5,'lag_1']==0
assert serving.loc[0,'rolling_mean_24']==0
try: predict(base.drop(columns='square_feet'))
except ValueError: pass
else: raise AssertionError('missing required metadata accepted')
print('P0-03 PASS')
'@ | python -B -
```

### P0-04 — Make demo readings reproducible

- [x] Replace random readings and hard-coded context in [data.js](data.js) with a fixed, identified sample from existing data. Show the source and available dates. Derive time fields consistently from the timestamp and agreed time zone.
- [x] Reload twice with identical filters and compare readings and totals. Check midnight, Sunday and Monday against the Python feature values. Verify the initial date range contains sample data.

**Verification** — app.py, data.js, app.js, index.html, vercel.json, .vercelignore. Red: GET /run returned 405. Green: 5,455 historical rows returned consistently. Both historical reload and range checks passed in installed Edge.

```powershell
@'
import pandas as pd
from fastapi.testclient import TestClient
from app import app
client=TestClient(app)
r=client.get('/run')
assert r.status_code==200,r.text[:200]
rows=r.json()
assert rows==client.get('/run').json() or all(abs(a['prediction']-b['prediction'])<1e-8 for a,b in zip(rows,client.get('/run').json()))
assert {x['building_id'] for x in rows}=={'32'}
source=pd.read_json('data/samples/sample_real.json')
assert rows[0]['meter_reading']==source.iloc[0].meter_reading
assert rows[0]['timestamp']=='2016-01-01T00:00:00Z'
print('P0-04 PASS',len(rows))
'@ | python -B -
```

### P0-05 — Distinguish zero, missing data and failure

- [x] In [app.py](app.py) and [data.js](data.js), preserve real zeros. Stop turning failed predictions into zero consumption, failed detection into normal readings, or request failures into successful responses. Show unavailable results explicitly.
- [x] Test zero against a nonzero prediction, missing values, invalid input and each service failing independently. Check HTTP status, response fields and visible dashboard state. An unavailable value must never enter totals as a measured zero.

**Verification** — app.py, data.js, app.js. Red: invalid timestamp returned a non-422 response. Green: real zero, invalid timestamp, each service failure and omitted target pass; UI rejects incomplete analysis and displays Unavailable; browser failure and zero checks passed.

```powershell
@'
import pandas as pd
from fastapi.testclient import TestClient
from unittest.mock import patch
import app
client=TestClient(app.app)
row=pd.read_json('data/samples/sample_real.json').iloc[0].to_dict()
row['timestamp']=str(row['timestamp'])
row['meter_reading']=0
assert client.post('/run',json=[row]).json()[0]['meter_reading']==0
assert client.post('/run',json=[dict(row,timestamp='bad')]).status_code==422
for service,field in [('predict','prediction'),('detect_anomalies','anomaly_flag'),('carbon_pipeline','CO2')]:
 with patch('backend.services.'+service,side_effect=RuntimeError('failure')):
  r=client.post('/run',json=[row])
  assert r.status_code==200 and r.json()[0][field] is None,(service,r.text)
r=client.post('/run',json=[{k:v for k,v in row.items() if k!='meter_reading'}])
assert r.status_code==200 and r.json()[0]['meter_reading'] is None,r.text
print('P0-05 PASS')
'@ | python -B -
```

### P0-06 — Stabilize anomaly decisions

- [x] Replace request-local min/max scaling in [anomaly_detection.py](ml/anomaly_detection.py) with a stable model decision or a threshold calibrated on prior data. Keep score units and severity consistent in [app.py](app.py) and [data.js](data.js).
- [x] Score the same reading alone, among identical readings and among varying readings. Its decision must remain stable. Verify a known normal reading is not automatically flagged and check the threshold boundary.

**Verification** — anomaly_detection.py, app.py, data.js. Red: single normal reading was flagged. Green: singleton, repeated and varied batch agree; fixed model decision zero is boundary.

```powershell
@'
import pandas as pd
from ml.anomaly_detection import detect_anomalies,load_model
d=pd.read_json('data/samples/sample_real.json').iloc[:50].copy()
full=detect_anomalies(d)
normal=full[full.anomaly_flag==0].iloc[0]
row=d.loc[[normal.name]]
single=detect_anomalies(row).iloc[0]
assert single.anomaly_flag==0
assert single.anomaly_score==normal.anomaly_score
same=detect_anomalies(pd.concat([row,row],ignore_index=True))
assert (same.anomaly_flag==0).all() and (same.anomaly_score==single.anomaly_score).all()
print('P0-06 PASS')
'@ | python -B -
```

### P0-07 — Use one emissions calculation

- [x] Make [carbon_engine.py](backend/carbon_engine.py) authoritative. Remove conflicting fallback calculations in [app.py](app.py) and [data.js](data.js). Identify units and factor source or mark the factor as a demo assumption. Keep actual and forecast emissions separate.
- [x] With a test factor of 0.4 kg CO₂/kWh, verify 100 kWh gives 40 kg CO₂ and zero gives zero. Test unknown meters, absent factors and calculation failure. Verify the browser displays the API result unchanged.

**Verification** — carbon_engine.py, app.py, data.js, app.js. Red: unknown meter used default factor. Green: actual and forecast emissions match known factors; unknown meter null. Browser zero and emissions unchanged checks passed.

```powershell
@'
import pandas as pd
from backend.carbon_engine import calculate_co2
d=pd.DataFrame({'meter':[0,0,99],'meter_reading':[100.,0.,50.],'prediction':[80.,10.,30.]})
r=calculate_co2(d)
assert r.CO2.iloc[:2].tolist()==[40,0]
assert pd.isna(r.CO2.iloc[2])
assert r.forecast_CO2.iloc[:2].tolist()==[32,4]
assert pd.isna(r.forecast_CO2.iloc[2])
print('P0-07 PASS')
'@ | python -B -
```

### P0-08 — Correct unsupported dashboard claims

- [x] In [app.py](app.py), [data.js](data.js), [charts.js](charts.js) and existing UI labels, describe actual minus forecast as a signed deviation. Remove or clearly label the assumed ±10% band, 26% savings and 0.12 tariff. Do not imply verified waste, statistical confidence or guaranteed savings.
- [x] Test positive, negative and zero deviations. Check labels, tooltips and recommendations. Confirm no monetary saving appears without a stated tariff and currency, and hypothetical results show their assumptions.

**Verification** — app.py, data.js, charts.js, index.html, app.js. Red: signed deviation absent. Green: signed deviations and unsupported labels checked; browser hypothetical-reduction and confidence-label checks passed.

```powershell
@'
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const context={window:{location:{hostname:'localhost'}}};
vm.createContext(context);vm.runInContext(fs.readFileSync('data.js','utf8'),context);
const out=vm.runInContext("_transformApiResponse([1,0,2].map((a,i)=>({building_id:'32',timestamp:'2016-01-01T0'+i+':00:00Z',meter_reading:a,prediction:1,CO2:0,anomaly_flag:0,anomaly_score:0})))",context);
assert.deepStrictEqual(Array.from(out.buildings['32'].series,p=>p.deviation),[0,-1,1]);
const text=fs.readFileSync('index.html','utf8')+fs.readFileSync('charts.js','utf8')+fs.readFileSync('app.js','utf8')+fs.readFileSync('data.js','utf8');
assert(!/confidence band|Conf\. Upper|Estimated Savings:|0\.26 \* 0\.12|rec\.saving\*0\.12/i.test(text));
assert(text.includes('Illustrative'));
console.log('P0-08 PASS');
'@ | node -
```

### P0-09 — Align filters, dates and comparisons

- [x] In [app.js](app.js) and [data.js](data.js), apply the same building selection and time range to cards, charts, tables and alerts. Include the entire final day using an exclusive next-day boundary. Keep periods disjoint and calculate energy and emissions trends separately.
- [x] Select one building and one day. Include the last hour and exclude the following midnight. Reconcile cards with plotted totals. Test different energy and emissions trends, missing prior data and a zero denominator. Show unavailable percentages where undefined.

**Verification** — data.js, app.js. Red: single-day selection returned 1118 rather than 20. Green: selected building, exclusive end, energy and CO2 trends, missing prior and zero denominator pass; browser day, meter and trend checks passed.

```powershell
@'
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const context={window:{location:{hostname:'localhost'}}};vm.createContext(context);
vm.runInContext(fs.readFileSync('data.js','utf8'),context);
const result=vm.runInContext(`(()=>{
const b={A:{meta:{id:'A',sqft:100},series:[
{ts:'2016-01-01T00:00:00Z',actual:10,co2:8,predicted:10},
{ts:'2016-01-02T00:00:00Z',actual:10,co2:2,predicted:10},
{ts:'2016-01-02T23:00:00Z',actual:10,co2:2,predicted:10},
{ts:'2016-01-03T00:00:00Z',actual:999,co2:999,predicted:999}
]},B:{meta:{id:'B',sqft:100},series:[{ts:'2016-01-02T12:00:00Z',actual:99,co2:99,predicted:99}]}};
const from=new Date('2016-01-02'),to=new Date('2016-01-03');
return {k:computeKPIs(b,from,to,['A']),d:aggregateDaily(b,['A'],from,to),trend:computeTrend(b,['A'],from,to),missing:computeTrend(b,['B'],from,to),zero:computeTrend({A:{series:[{ts:'2016-01-01T00:00:00Z',actual:0,co2:0},{ts:'2016-01-02T00:00:00Z',actual:1,co2:1}]}},['A'],from,to)}
})()`,context);
assert.equal(result.k.totalKwh,20);assert.equal(result.d.length,1);assert.equal(result.d[0].kwh,20);
assert.equal(result.trend.pct,100);assert.equal(result.trend.co2Pct,-50);
assert.equal(result.missing.pct,null);assert.equal(result.zero.pct,null);
console.log('P0-09 PASS');
'@ | node -
```

## Completion

- [x] Record the failing and passing test commands and observed results for each ID here. Run the combined regression checks and review the final diff against [agent.md](agent.md).


### Final regression run

- Python regression cases P0-01 through P0-07: PASS in one process after the final edits.
- Node regression cases P0-08 and P0-09: PASS in one process after the final edits.
- Additional API, feature and threshold checks: PASS.
- Playwright installed Microsoft Edge, headless: both browser cases passed. The sandbox Chromium executable was missing and sandboxed Edge closed on launch. The browser tests succeeded using approved external execution with the existing Edge installation. CDN requests were blocked to exercise the existing dashboard chart fallback. The tests used local files and intercepted API responses; no hosted deployment was performed.
- Scope review: existing files edited in place. The Vercel include and ignore rules changed only to package the existing historical demo sample. The sample covers building 32 and electricity; comparison is disabled when fewer than two buildings are selected. Model files were not retrained or replaced. Exact hourly lags now handle gaps, while zero remains the existing training convention for unavailable historical lag/window values. Historical model metrics have not been re-established under this corrected feature logic.

#### Additional API and feature checks

```powershell
@'
import pandas as pd,numpy as np
from unittest.mock import patch
from fastapi.testclient import TestClient
import app
from ml.predict import create_features,validate,model
from ml.anomaly_detection import detect_anomalies
row=pd.read_json('data/samples/sample_real.json').iloc[0].to_dict();row['timestamp']=str(row['timestamp'])
client=TestClient(app.app)
assert client.post('/run',json=[row,dict(row,meter='0')]).status_code==422
assert client.post('/run',json=[dict(row,meter='bad')]).status_code==422
assert client.post('/run',json=[dict(row,meter_reading=-1)]).status_code==422
d=pd.DataFrame([dict(row,timestamp='2016-01-03T23:00:00Z'),dict(row,timestamp='2016-01-04T00:00:00Z')])
d=d.drop(columns=[c for c in d.columns if c.endswith('_missing')])
f=create_features(validate(d))
assert f.day_of_week.tolist()==[6,0] and f.hour.tolist()==[23,0]
assert f.is_weekend.tolist()==[1,0] and set(model.feature_names_in_)<=set(f.columns)
class DecisionModel:
 def decision_function(self,X): return np.array([.001,0,-.001])
with patch('ml.anomaly_detection.load_model',return_value=DecisionModel()):
 x=detect_anomalies(pd.DataFrame([row,row,row]))
 assert x.anomaly_flag.tolist()==[0,0,1]
 assert x.anomaly_score.iloc[0]<.5 and x.anomaly_score.iloc[1]==.5 and x.anomaly_score.iloc[2]>.5
r=client.post('/run',json=[dict(row,meter_reading=0)]).json()[0]
assert r['meter_reading']==r['CO2']==0 and r['deviation']==round(-r['prediction'],4)
assert r['forecast_CO2']==r['prediction']*r['emission_factor']
unknown=client.post('/run',json=[dict(row,meter=99)]).json()[0]
assert unknown['CO2'] is None and unknown['forecast_CO2'] is None
print('Additional acceptance checks PASS')
'@ | python -B -
```

#### Historical sample in Edge (real API response)

```powershell
@'
from pathlib import Path
from fastapi.testclient import TestClient
from app import app
from playwright.sync_api import sync_playwright
rows=TestClient(app).get('/run').json()
assert len(rows)==5455
with sync_playwright() as p:
 browser=p.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page()
 page.route('https://**/*',lambda route:route.abort())
 page.route('**/run',lambda route:route.fulfill(json=rows,headers={'Access-Control-Allow-Origin':'*'}))
 page.goto(Path('index.html').resolve().as_uri())
 page.wait_for_load_state('networkidle')
 page.locator('#dashboardStatus').get_by_text('Historical demo',exact=False).wait_for()
 assert page.locator('#buildingFilter option').all_text_contents()==['Building 32']
 assert page.locator('#dateTo').input_value()=='2016-12-31'
 first=page.locator('#kpiEnergy .kpi-value').inner_text()
 assert first not in ['...', 'Unavailable']
 page.reload();page.wait_for_load_state('networkidle')
 page.locator('#dashboardStatus').get_by_text('Historical demo',exact=False).wait_for()
 assert page.locator('#kpiEnergy .kpi-value').inner_text()==first
 assert page.locator('[data-mode="comparison"]').is_disabled()
 page.locator('#dateFrom').fill('2016-01-01')
 page.locator('#dateTo').fill('2016-01-01')
 page.locator('#dateTo').dispatch_event('change')
 expected=sum(r['meter_reading'] for r in rows if r['timestamp'].startswith('2016-01-01'))
 actual=page.locator('#kpiEnergy .kpi-value').inner_text()
 assert actual==page.evaluate("(n)=>n>=1000?(n/1000).toFixed(1)+'K':n.toLocaleString()",expected),(actual,expected)
 assert 'Comparison unavailable' in page.locator('#kpiEnergy .kpi-trend').inner_text()
 assert 'hypothetical reduction' in page.locator('#recsContainer').inner_text().lower()
 assert 'Confidence band' not in page.locator('body').inner_text()
 page.unroute('**/run')
 page.route('**/run',lambda route:route.fulfill(status=500,json={'detail':'test failure'},headers={'Access-Control-Allow-Origin':'*'}))
 page.locator('#refreshBtn').click()
 page.locator('#kpiEnergy .kpi-value').get_by_text('Unavailable',exact=True).wait_for()
 browser.close()
print('Browser PASS')
'@ | python -B -
```

#### Dashboard edge cases in Edge (controlled API response)

```powershell
@'
from pathlib import Path
from playwright.sync_api import sync_playwright
def row(b,ts,a,p,c):
 return dict(building_id=b,square_feet=100,primary_use='Office',timestamp=ts,
    meter=0,meter_reading=a,prediction=p,CO2=c,anomaly_flag=0,anomaly_score=0,severity='Normal')
rows=[row('A','2016-01-01T00:00:00Z',10,9,8),
 row('A','2016-01-02T00:00:00Z',0,50,0),
 row('A','2016-01-02T23:00:00Z',20,10,4),
 row('A','2016-01-03T00:00:00Z',999,999,999),
 row('B','2016-01-02T12:00:00Z',99,99,99)]
with sync_playwright() as p:
 browser=p.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page()
 page.route('https://**/*',lambda route:route.abort())
 page.route('**/run',lambda route:route.fulfill(json=rows,headers={'Access-Control-Allow-Origin':'*'}))
 page.goto(Path('index.html').resolve().as_uri());page.wait_for_load_state('networkidle')
 page.get_by_text('Historical demo',exact=False).wait_for()
 page.locator('#buildingFilter').select_option(['A'])
 page.locator('#dateFrom').fill('2016-01-02')
 page.locator('#dateTo').fill('2016-01-02')
 page.locator('#dateTo').dispatch_event('change')
 assert page.locator('#kpiEnergy .kpi-value').inner_text()=='20'
 assert page.locator('#kpiCo2 .kpi-value').inner_text()=='4'
 assert '100%' in page.locator('#kpiEnergy .kpi-trend').inner_text()
 assert '50%' in page.locator('#kpiCo2 .kpi-trend').inner_text()
 assert page.locator('[data-mode="comparison"]').is_disabled()
 page.unroute('**/run')
 rows[1]['prediction']=None
 page.route('**/run',lambda route:route.fulfill(json=rows,headers={'Access-Control-Allow-Origin':'*'}))
 page.locator('#refreshBtn').click()
 page.locator('#kpiEnergy .kpi-value').get_by_text('Unavailable',exact=True).wait_for()
 assert page.locator('#mode-overview').is_hidden()
 browser.close()
print('Browser edge-case PASS')
'@ | python -B -
```


# Phase 2 — ML Pipeline Refactoring

Scope: ML pipeline and folder organization from sections 3, 5 and 7 of the technical review. Preserve Phase 1 behavior. FastAPI and deployment path changes are limited to the ML integration.

## Installed skills

- `tdd` — test-first regression cases and integration tests (`~/.agents/skills/tdd/SKILL.md`).
- `fastapi` — verify /run contract after package and artifact changes (`~/.agents/skills/fastapi/SKILL.md`).
- `webapp-testing` — verify the existing dashboard with updated inference (`~/.agents/skills/webapp-testing/SKILL.md`).

## Tasks

- [x] ML-01 — Organize existing ML scripts, datasets, artifacts and evaluation reports into focused folders. Update imports, paths, documentation and deployment bundling. Keep prior trained artifacts for comparison. Remove only verified disposable generated caches/logs; preserve the nested repository and source data.
- [x] ML-02 — Correct temporal splits and validation folds so timestamps never overlap. Recompute time-aware features, retain observed readings, avoid backward/interpolated future values and fit missing-value statistics on training only. Document limitations of the already-cleaned dataset.
- [x] ML-03 — Refactor the repeated training code using a model Strategy registry, simple factory and shared scikit-learn pipeline. Use deterministic seeds, a single parameter mapping (including learning_rate), optional Optuna, and consistent target transformation.
- [x] ML-04 — Compare all saved forecasting models and retrain/evaluate Random Forest, XGBoost, CatBoost and baseline mean/last/24h/168h on common time windows. Select using validation MAE, reserve temporal test for retrospective reporting, report MAE/RMSE/R²/WAPE including per-meter/building results and coverage. Clearly document one-hour-ahead assumptions and assess the separate recursive day horizon.
- [x] ML-05 — Correct error plots and persist a reproducible selection manifest with artifact paths, parameters, versions, dataset hash, feature schema and metrics. Support a baseline winner, keep prior artifacts, and verify a loaded artifact matches the selected method.
- [x] ML-06 — Train anomaly detector on explicit features and chronological multi-building data. Evaluate on held-out observations and labeled synthetic perturbations, distinguish synthetic metrics from real-world precision/recall.
- [x] ML-07 — Run all Phase 2 tests plus Phase 1 regression tests on the new structure, check API/browser behavior and document known limitations.

### ML-01 verification
Moved existing source to ml/, datasets to data/, legacy models to models/legacy/ and plots to reports/legacy/. Removed only generated Python caches and CatBoost logs. Updated imports and deployment paths. Before/after API test: python -B with FastAPI TestClient(app).get('/run') returned HTTP 200 and 5,455 historical rows. Prior model files remain available. The byte-identical duplicate of the selected model was removed after verifying its hash. The selected file remains as best_model.pkl. Updated README, repository structure documentation, and verified deployment include paths.


### ML-02 verification

- Red: the original split divided seven identical timestamps between training and evaluation; the assertion train.timestamp.max() < test.timestamp.min() failed.
- Green: `python -B -m pytest -q -p no:cacheprovider tests/test_ml_pipeline.py` checks unique timestamp boundaries, expanding temporal folds, retained zero streaks and spikes, future-invariance, restored weather missingness and exact hourly lags. The training and serving feature values match including availability flags and missing values; trained imputer median is independently checked.
- The source raw meter/weather/building files are absent here. The current raw cleaning functions are tested on controlled fixtures. The actual experiments use the preserved 479,075-row cleaned CSV. Previous target clipping and missing observations cannot be recovered; flagged missing weather is restored before fitting and inference.

### ML-03 verification

- Reused the existing training script, extracted the repeated model construction into ml/models.py, and used the shared transformer, strategy/factory and TransformedTargetRegressor. Baselines implement the same fit/predict contract. The target inverse transform is applied once, in a single shared prediction function.
- `python -B -m pytest -q -p no:cacheprovider tests/test_ml_pipeline.py` checks the log target inverse, training-only imputation, unknown categories, zero-aware baseline fallback and learning_rate factory mapping. Optional seeded Optuna uses chronological folds. A CatBoost tuning test reproduced a constant-target early fold failure; constant folds now use the known fold target as the prediction, avoiding a model fit with no target variation.
- Added pinned optional training/test dependencies and matched pandas to actual training version 2.3.3. `uv lock --offline` was blocked by sandbox cache permissions; `uv lock` with approved external execution succeeded (58 resolved packages).

### ML-04 verification

Actual command: `python -B -u -m ml.model_pipeline --trials 0`. Exit 0. All three models were trained on the same 280,654 rows with seeded fixed configurations (no full-dataset Optuna sweep). Selection used the 99,365-row validation period, before scoring the 99,056-row test period.

| Split | Records | UTC range |
| --- | ---: | --- |
| Train | 280,654 | 2016-01-01 00:00 to 2016-08-07 13:00 |
| Validation | 99,365 | 2016-08-07 14:00 to 2016-10-19 18:00 |
| Test | 99,056 | 2016-10-19 19:00 to 2016-12-31 23:00 |

| Current method | Validation MAE | Test MAE | Test RMSE | Test R² | Test WAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-meter mean | 194.80 | 215.75 | 390.49 | 0.23394 | 87.20% |
| Previous reading | 23.01 | **28.68** | 101.58 | 0.94816 | 11.59% |
| Previous day | 45.27 | 59.79 | 192.64 | 0.81357 | 24.16% |
| Previous week | 51.06 | 80.68 | 240.29 | 0.70993 | 32.61% |
| Random Forest | **21.44** | 29.93 | **100.04** | **0.94973** | 12.10% |
| XGBoost | 22.25 | 30.69 | 104.91 | 0.94470 | 12.40% |
| CatBoost | 23.69 | 31.99 | 104.15 | 0.94551 | 12.93% |

Random Forest was selected by validation MAE. The previous-reading baseline has lower test MAE; do not use test MAE to retroactively choose the serving artifact. Legacy Random Forest, XGBoost and CatBoost were also evaluated with rebuilt history and training-only numeric median imputation: legacy test R² 0.94843, 0.94225 and 0.94431 respectively. The old best_model.pkl matches the old RF metrics.

The main experiment uses observed history up to each hour and known target-time weather/context. Test history coverage is 99.94% for 1h, 99.21% for 24h and 98.02% for 168h. Results are mixed-meter aggregates of original reading units. Separate meter and building+meter results are stored in reports/phase2/grouped_metrics.csv.

Additional command: `python -B -u -m ml.model_pipeline --horizon-only` — exit 0. Two day origins (2016-10-20 and 2016-12-31) with future actual targets hidden and recursively replaced by forecasts; 114 endpoint rows per strategy at hour 24. Previous day baseline led endpoint MAE 51.43. Random Forest 64.78, XGBoost 63.36, CatBoost 66.89. This limited experiment supplies historical context/weather at target time, so future weather accuracy is unverified. The regression test proved changing all future targets does not change the recursive predictions.

Results: [metrics.csv](reports/phase2/metrics.csv), [grouped_metrics.csv](reports/phase2/grouped_metrics.csv), [horizon_24h_metrics.csv](reports/phase2/horizon_24h_metrics.csv).

### ML-05 verification

- Saved the validation winner, candidate artifact mapping, configuration, seed, versions, feature names, dataset and selected artifact SHA-256 in [selection.json](models/selection.json). Regenerated the error plots in original units and feature importance for the selected model.
- Red: a missing selection manifest silently loaded an older artifact when present. Green: `test_metrics_and_manifest_reject_tampered_artifact` requires an explicit selection, rejects corrupt artifact hashes and validates baseline artifacts. The integration test verifies the selected model matches minimum validation MAE and the actual artifact hash. The winner's duplicate byte-identical serialized copy was removed.
- Preserved original model binaries under models/legacy/. No test data was used to select the serving model.

### ML-06 verification

Actual command: `python -B -u -m ml.train_anomaly` — exit 0. Trained on 380,019 rows from 35 buildings; held-out observations: 99,056 rows from 35 buildings. The model has 7 explicitly named features. The artifact and schema are checked against models/anomaly_selection.json at startup. Batch invariance and threshold behavior passed the Phase 1 and Phase 2 regression tests.

| Synthetic stress test | Legacy | Current |
| --- | ---: | ---: |
| Precision | 0.5117 | 0.9319 |
| Recall | 0.5160 | 0.5750 |
| F1 | 0.5138 | 0.7112 |
| Reference flag rate | 49.25% | 4.20% |

2,000 reference readings and 2,000 injected 10x consumption readings. Original observations are not verified normal; these are controlled synthetic metrics, not measured real-world anomaly accuracy. [anomaly_metrics.json](reports/phase2/anomaly_metrics.json).


### ML-07 verification — complete

- `python -B -m pytest -q -p no:cacheprovider tests/test_ml_pipeline.py` — **14 passed**, including the three optional tuning strategy tests (one trial each on the controlled fixture), artifact and deployment path tests, recursive no-leak test, and the API contract.
- Executed all ten non-browser Phase 1 PowerShell regression blocks above using their updated paths: P0-01 through P0-09 and Additional acceptance checks all PASS.
- Executed both Phase 1 Playwright scripts above with installed headless Microsoft Edge and the actual selected-model API output, plus controlled edge-case fixtures. Browser PASS and Browser edge-case PASS. External execution was approved after sandboxed browser launch had failed in Phase 1. Chart CDN remained blocked to cover the established local fallback.
- `git -c core.whitespace=cr-at-eol diff --check -- app.py .gitignore README.md REPOSITORY_STRUCTURE.md requirements.txt` — exit 0. Existing CRLF convention retained.
- `uv lock` — exit 0 with pinned training/test extras and pandas matching the training environment. Deployment JSON includes current model and anomaly manifests/artifacts and the existing historical sample. Local tests exercised the API; a real Vercel build/deployment was not performed in this phase.
- Dataset is the original cleaned data with exact SHA-256 recorded. Source raw files are unavailable. Phase 2 revised raw-cleaning behavior and tests but cannot reverse old transformations in the historical evaluation dataset. Models and reports are local portfolio artifacts. The previous-reading baseline still wins test MAE and the two-day recursive replay favors the previous-day baseline at hour 24.

**Phase 2 status: Complete.** All seven tasks are verified. No changes were made to dashboard logic or unrelated application features in Phase 2. Existing nested Git repository and local tooling were preserved.


# Phase 3 — Backend Refactoring

Scope: the backend concerns and patterns in sections 3–5 of the technical review. Reorganize the existing FastAPI application into a modular backend, preserve the Phase 1 dashboard contract and Phase 2 model artifacts. Use the existing historical JSON source through a repository. Persistent database integration belongs to Phase 4.

## Installed skills

- `fastapi` — typed endpoints, Pydantic schemas, APIRouter, dependency injection and error responses (`~/.agents/skills/fastapi/SKILL.md`).
- `tdd` — regression-first behavior tests for every backend change (`~/.agents/skills/tdd/SKILL.md`).
- `webapp-testing` — existing dashboard compatibility and failure states (`~/.agents/skills/webapp-testing/SKILL.md`).

## Tasks

- [x] BE-01 — Add Pydantic schemas and the request adapter. Validate canonical reading identity and UTC timestamp, finite nonnegative meter readings, metadata types and ranges. Accept an omitted actual reading, preserve real zero and legacy numeric IDs. Enforce 10,000 rows and 8 MiB per POST request; reject duplicate keys and invalid requests with safe 422/413 responses.
- [x] BE-02 — Extract the existing analysis orchestration into a Service Layer / Facade with injected prediction, anomaly and carbon functions. Use one identity-safe alignment method for all stages. Preserve order, cardinality, nulls, signed deviations, actual and forecast emissions. Isolate stage failures and log them without exposing internal exception text.
- [x] BE-03 — Extract the historical JSON repository and use a dependency-injected router. Organize the existing carbon engine and backend files under backend/. Keep GET and POST /run as compatibility routes and retain app:app and the Vercel entry point. Test substituted repositories and unavailable data.
- [ ] BE-04 — Expose typed /api/series, /api/anomalies, /api/summary and /api/forecast endpoints using the same analysis services. Apply building/meter and half-open UTC date filters after computation to retain forecast history. Summary groups by building and meter, records availability and hourly coverage, preserves unavailable totals, uses the existing emissions values.
- [ ] BE-05 — Configure CORS for loopback development and explicitly configured origins only. Add safe validation, repository and unexpected failure responses with useful server-side logging. Update Vercel routing and check deployment asset inclusion. Keep the current data/model artifacts and UI behavior.
- [ ] BE-06 — Run backend regression tests, existing ML and Phase 1 checks, browser compatibility and final structure review. Update README and structure report. Record exact test commands and outcomes for each task.

### BE-01 verification
Red: five invalid metadata inputs returned 200 instead of 422 and the OpenAPI request had no maxItems or typed response. Green: python -B -m pytest -q -p no:cacheprovider tests/test_backend.py -k "not cors" — 8 passed (validation, typed OpenAPI, row/body limits, zero and prediction-only input). Added backend/schemas.py, adapters.py and request_limits.py, then integrated the existing /run route. CORS is tracked under BE-05.

### BE-02 verification
Red: reordered carbon results were attached to the wrong meters (5 and 40 kg instead of 40 and 5); a prediction result with one missing identity silently left a partial stage. Green: python -B -m pytest -q -p no:cacheprovider tests/test_backend.py -k "not cors" — 12 passed. backend/services.py now injects the existing computations and checks exact identity coverage, one-to-one cardinality and valid values before any stage is attached. The prior P0 patch tests now target the injected provider. Zero, forecast-only input, untrusted output fields and streamed request limits also passed.

### BE-03 verification
Red: carbon totals incorrectly required square-foot/occupancy metadata; repository injection was absent. Green: python -B -m pytest -q -p no:cacheprovider tests/test_backend.py -k "not cors" — 14 passed. Carbon now computes totals independently of intensity metadata and leaves undefined intensities null. Moved carbon_engine.py under backend/, created backend/repository.py, routes.py and main.py, kept root app:app compatibility and updated api/index.py. Injected temporary JSON served one validated reading; missing file returned safe 503. Stage-level lazy forecast import prevents missing artifacts from breaking application startup.

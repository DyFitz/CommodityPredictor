# CommodityPredictor - WPF Frontend + FastAPI Backend

A full-stack application for predicting commodity prices using a **modular Python/FastAPI backend** with machine learning and a **modern WPF C# frontend** for visualisation.

> Models supported: **QRF** (Quantile Random Forest) and **XGB** (XGBoost with pinball loss).  
> Forecasts include **forecast** and **5 – 95%** confidence intervals, calibrated on past forecast errors.  
> Works with one or many CSV files (autocombines and dedups).

![UI](./AnalysisUI.png)

---

## Since Submission

This is the project from my MSc dissertation (University of Glasgow, September 2025). The code exactly as submitted is tagged [`v1.0-dissertation`](../../releases/tag/v1.0-dissertation), and the dissertation describes that version.

Since then I have fixed bugs and updated dependencies so the project installs and runs today, without changing its design. Each change is listed with its reason in [CHANGELOG.md](./CHANGELOG.md). If you used an earlier copy, retrain both models after updating.

---

## Known Limitations

- **Intervals are calibrated, not exact.** Training measures how far forecasts missed on the last year of data and sizes the 90% band from that (see CHANGELOG.md). On the sample data the band then held the real price 83% to 100% of the time from 1 to 90 days ahead. Calibration assumes the future behaves like the recent past, and short-range bands are on the cautious side.
- **Training is slower** because of that calibration: about 20 seconds for XGBoost and 1.5 minutes for QRF on the sample data.
- **The models rarely beat a simple baseline.** On the sample data, "tomorrow's price equals today's" is about as accurate as either model. That is common for prices, which move close to a random walk.
- **Outside drivers are held at their last value.** Weather and supply columns are copied forward unchanged for every future day.
- **Sample data only.** The bundled CSVs are mock data that show how the system works; results on real prices will differ.

A rebuild that addresses these points (direct multi-horizon forecasts, models of price changes rather than levels, and a proper backtest) is planned as a separate project.

---

## Project Layout

```
CommodityPredictor/
│
├── backend/
│   ├─ app/
│   │  ├─ config/
│   │  │  └─ models.json
│   │  ├─ data/
│   │  │  └─ *.csv
│   │  ├─ models/
│   │  │  ├─ __init__.py
│   │  │  ├─ base_forecast_model.py
│   │  │  ├─ calibration.py
│   │  │  ├─ xgb_model.py
│   │  │  ├─ qrf_model.py
│   │  │  └─ *.joblib
│   │  ├─ routes/
│   │  │  ├─ __init__.py
│   │  │  ├─ predict.py
│   │  │  ├─ train.py
│   │  │  └─ upload.py
│   │  ├─ services/
│   │  │  ├─ __init__.py
│   │  │  ├─ combine_csv.py
│   │  │  └─ model_manager.py
│   │  ├─ utils/
│   │  │  ├─ __init__.py
│   │  │  ├─ data_loader.py
│   │  │  ├─ log_config.py
│   │  │  └─ paths.py
│   │  ├─ __init__.py
│   │  └─ app.py
│   │
│   ├─ logs/
│   │  └─ server.log
│   ├─ tests/
│   │  ├─ testdata/
│   │  │  ├─ models.json
│   │  │  └─ *.csv
│   │  ├─ conftest.py
│   │  ├─ integration_test.py
│   │  ├─ test_api_errors.py
│   │  ├─ test_api_forecast.py
│   │  ├─ test_fixes_since_submission.py
│   │  ├─ test_manager_config.py
│   │  ├─ test_models_prepare.py
│   │  ├─ test_services_combine.py
│   │  ├─ test_upload.py
│   │  └─ test_utils_data_loader.py
│   ├─ environment.yml
│   ├─ requirements.txt
│   └─ pytest.ini
│
├── frontend/
│   ├─ CommodityPredictor.sln
│   ├─ CommodityPredictorUI/
│   │  ├─ CommodityPredictorUI.csproj
│   │  ├─ App.xaml
│   │  ├─ App.xaml.cs
│   │  ├─ AssemblyInfo.cs
│   │  ├─ Charting/
│   │  │  ├─ ChartBuilder.cs
│   │  │  └─ ChartFactory.cs
│   │  ├─ Framework/
│   │  │  ├─ RelayCommand.cs
│   │  │  └─ ViewModelBase.cs
│   │  ├─ Infrastructure/
│   │  │  └─ BackendHost.cs
│   │  ├─ Models/
│   │  │  ├─ History.cs
│   │  │  ├─ Forecast.cs
│   │  │  └─ PredictionDto.cs
│   │  ├─ Services/
│   │  │  ├─ BackendClient.cs
│   │  │  └─ PredictionParser.cs
│   │  ├─ ViewModels/
│   │  │  └─ AnalysisViewModel.cs
│   │  └─ Views/
│   │     ├─ AnalysisView.xaml
│   │     └─ AnalysisView.xaml.cs
│   └─ CommodityPredictorUI.Tests/
│      ├─ TestData/
│      │  └─ *.csv
│      ├─ CommodityPredictorUI.Tests.csproj
│      ├─ ChartingTests.cs
│      ├─ CommandAndViewModelTests.cs
│      ├─ IntegrationTests.cs
│      └─ ParserTests.cs
│
├── .gitignore
├── AnalysisUI.png
├── CHANGELOG.md
├── LICENSE
└── README.md
```
---

## Requirements

- **.NET 10 SDK** (for the WPF app and tests)
- **Visual Studio 2026** (version 18) with the **.NET desktop development** workload, if you use Visual Studio. Visual Studio 2022 cannot build .NET 10 projects.
- **Conda**, ideally through [Miniforge](https://conda-forge.org/download/) (free for everyone; the frontend's "BackendHost" requires it)
- **Python 3.12** (installed for you in the Conda env from environment.yml)

The environment uses only the conda-forge channel, which is free to use. Anaconda's own "defaults" channel needs a paid licence at larger companies, so it is not used.

If you prefer pip, `backend/requirements.txt` lists the same packages for running the backend or its tests by hand. The WPF app itself still starts the backend through Conda.

---

## How to Run

### Option A - Launch Everything from the WPF App (recommended)

1. Open the solution in **Visual Studio** and set the WPF project as startup.
2. Run.
3. The app will:
  - locate the backend/ folder;
  - find Conda (the CONDA_EXE variable, the usual Miniforge, Miniconda or Anaconda folders, then the PATH);
  - create/verify the "commodity-predictor" Conda env from backend/environment.yml;
  - start **uvicorn** (http://127.0.0.1:8000) and wait until /openapi.json answers with this app's title;
  - stop the backend it started when the app closes.

The first run creates the Conda environment, which can take several minutes.

From a terminal instead of Visual Studio:

```
cd frontend
dotnet run --project CommodityPredictorUI
```

**Workflow in the UI:**
- **Upload CSV** -> pick one or many CSV files.  
- **Train** -> select **qrf** or **xgb** and train on the combined dataset.  
- **Predict** -> enter a target date (YYYY-MM-DD, four-digit year) and request forecast.  

**CSV expectations:** a "date" column (ISO parseable) and a "spot_price" column. Extra columns are treated as features.

---

### Option B - Run via the Backend

In a terminal:

```
# 1) Create the environment from backend/environment.yml

conda env create -f backend/environment.yml
conda activate commodity-predictor

# 2) Start FastAPI from the backend folder

cd backend
uvicorn app.app:app --host 127.0.0.1 --port 8000
```

Then run the WPF app (it will detect the live backend and won't create another one). Stop this backend with Ctrl+C before testing code changes, otherwise the app keeps using it.

---

## API (used by the frontend)

- **POST /upload** (multipart form)
  - field: files (one or more CSVs)
  - query: ?dedup=true|false (optional with default true)
  - response: { "saved_files": [...], "combined": "<full path>/backend/app/data/combined_data.csv", "warnings": [...] }
  - warnings: notes such as repeated dates that were resolved (the last row for each date is kept)
  - a date that cannot be read returns HTTP 422 naming the file, row and value

- **POST /train/{model}**
  - model: "qrf" or "xgb"
  - response: { "status": "success", "model": "xgb", "saved_to": "<full path>/backend/app/models/xgb.joblib" }
  - training also calibrates the intervals, so it takes longer than before (see Known Limitations)

- **GET /predict/{model}/{YYYY-MM-DD}**
  - query: with_history=true|false (default **true** - response includes observed history series)
  - response for a future date (with history):  
    ```json
    {
      "model": "XGBoostForecast",
      "date": "2026-06-02",
      "lower": 1025.6, "median": 1151.9, "upper": 1229.8,
      "in_sample": false,
      "trajectory": [{ "model": "...", "date": "2025-06-02", "lower": ..., "median": ..., "upper": ... }, ...],
      "history": [{ "date": "2020-01-01", "spot_price": 1177.41 }, ...],
      "series": [{ "date": "...", "median": ..., "lower": ..., "upper": ..., "in_sample": true }, ...]   // history and forecast in one list, for plotting
    }
    ```
  - trajectory holds one row per step from the day after the last observed price to the target date.
  - If the target date is inside the observed range, in_sample is true, median holds the observed spot_price, lower/upper are null and there is no trajectory.
  - Dates more than 366 days after the last observation are refused (HTTP 422).

---

## Testing

### Backend (pytest)

```
conda activate commodity-predictor
cd backend
pytest
```

Coverage includes:
- end to end **train -> predict** for both models;
- error mapping (404/422/500);
- upload and combine behaviour, including repeated and unreadable dates;
- model/config plumbing and deterministic outputs;
- data loader fallbacks;
- every fix since submission (test_fixes_since_submission.py): ordered intervals, business-day steps, the 366-day limit, the rolling-mean fix and calibration.

The tests write to temporary folders, so they never touch backend/app/data or the trained models.

### Frontend (.NET)

```
cd frontend
dotnet test
```

Tests include:
- **IntegrationTests.cs** - boots a real backend (via BackendHost) and runs upload -> train -> predict -> parse;
- Parser and charting tests;
- ViewModel and command enable/disable logic.

> If Conda or uvicorn aren’t available the integration test marks itself inconclusive. Unit tests still run fine.

---

## Data and Configuration

- **Runtime data:** backend/app/data/ (always this folder, whichever folder the backend is started from)  
  - The last combined dataset is written as combined_data.csv.  
  - Each combine also writes a unique snapshot (combined_data_<uuid>.csv).
  - Set COMMODITY_PREDICTOR_DATA_DIR to use a different folder.

- **Trained models:** backend/app/models/qrf.joblib and xgb.joblib  
  - Each training overwrites the file for that model, including its calibration.
  - Set COMMODITY_PREDICTOR_MODELS_DIR to use a different folder.

- **Test data:** frontend/CommodityPredictorUI.Tests/TestData/ and backend/tests/testdata/  
  - The repo includes **27 mock CSVs** you can use for local testing.

- **Model settings:** backend/app/config/models.json
  - Defines hyperparameters for **qrf** and **xgb** and seeds for determinism.  
  - Required keys include lags, rolling_window, and model specific parameters.

---

## Troubleshooting

- **Conda was not found**  
  Install [Miniforge](https://conda-forge.org/download/), or open your Conda prompt and run `conda init cmd.exe` (or `conda init powershell`) once, then restart Visual Studio or the app.

- **The project won't build (NETSDK1045 or NETSDK1209)**  
  Install the .NET 10 SDK and use Visual Studio 2026. Check with `dotnet --list-sdks`.

- **Port 8000 is already used by another program**  
  The app now says so at start-up. Stop the other program, or change the port in BackendHost.cs, BackendClient.cs and the manual uvicorn command.

- **Results look out of date after changing the code**  
  An old backend is still running on port 8000. Close the app, stop any uvicorn you started by hand, then start again.

- **Dataset not found when training**  
  Upload CSVs first.

- **Predict button stays greyed out**  
  The target date must be YYYY-MM-DD with a four-digit year, for example 2026-06-02.

- **Forecast looks empty**  
  Ensure the target date is after the range in the combined CSV (or inside it to return the observed price), no more than 366 days after the last date, and in ISO format so PredictionParser can read it.

---

## Licence

MIT. See [LICENSE](./LICENSE).

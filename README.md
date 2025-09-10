# CommodityPredictor - WPF Frontend + FastAPI Backend

A full-stack application for predicting commodity prices using a **modular Python/FastAPI backend** with machine learning and a **modern WPF C# frontend** for visualisation.

> Models supported: **QRF** (Quantile Random Forest) and **XGB** (XGBoost with pinball loss).  
> Forecasts include **forecast** and **5 – 95%** confidence intervals.  
> Works with one or many CSV files (autocombines and dedups).

![UI](./AnalysisUI.png)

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
│   │  │  ├─ xgb_model.py
│   │  │  └─ qrf_model.py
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
│   │  │  └─ log_config.py
│   │  ├─ __init__.py
│   │  └─ app.py
│   │
│   ├─ logs/
│   │  └─ server.log
│   ├─ tests/
│   |  ├─ TestData/
│   |  |  ├─ models.json
│   |  │  └─ *.csv
│   |  ├─ conftest.py
│   |  ├─ integration_test.py
│   |  ├─ test_api_errors.py
│   |  ├─ test_api_forecast.py
│   |  ├─ test_manager_config.py
│   |  ├─ test_models_prepare.py
│   |  ├─ test_services_combine.py
│   |  ├─ test_upload.py
│   |  └─ test_utils_data_loader.py
│   ├─ environment.yml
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
└── README.md
```
---

## Requirements

- **.NET 8 SDK** (for the WPF app and tests)
- **Anaconda** (the frontend's "BackendHost" requires it)
- **Python 3.10+** (via Conda env from environment.yml)

---

## How to Run

### Option A - Launch Everything from the WPF App (recommended)

1. Open the solution in **Visual Studio** and set the WPF project as startup.
2. Run.
3. The app will:
  - locate the backend/ folder;
  - ensure Conda is installed;
  - create/verify the "commodity-predictor" Conda env from backend/environment.yml;
  - start **uvicorn** (http://127.0.0.1:8000) and wait for /openapi.json.

**Workflow in the UI:**
- **Upload CSV** -> pick one or many CSV files.  
- **Train** -> select **qrf** or **xgb** and train on the combined dataset.  
- **Predict** -> enter a target date (YYYY-MM-DD) and request forecast.  

**CSV expectations:** a "date" column (ISO parseable) and a "spot_price" column. Extra columns are treated as features.

---

### Option B - Run via the Backend

In a terminal:

```
# 1) Create the environment from backend/environment.yml

conda env create -n commodity-predictor -f backend/environment.yml
conda activate commodity-predictor

# 2) Start FastAPI (choose the import path that matches the repo layout)

uvicorn app.app:app --host 127.0.0.1 --port 8000       # package layout (backend/app/app.py)
```

Then run the WPF app (it will detect the live backend and won't create another one).

---

## API (used by the frontend)

- **POST /upload** (multipart form)
  - field: files (one or more CSVs)
  - query: ?dedup=true|false (optional with default true)
  - response: { "saved_files": [...], "combined": "app/data/combined_data.csv" }

- **POST /train/{model}**
  - model: "qrf" or "xgb"
  - response: { "model": "...", "artifact": "...", ... }

- **GET /predict/{model}/{YYYY-MM-DD}**
  - query: with_history=true|false (default **true** - response includes observed history series)
  - response (with history):  
    ```json
    {
      "history": [{ "date": "2024-06-01", "spot_price": 1234.5 }, ...],
      "forecast": { "date": "2026-06-01", "median": 1200.1, "lower": 1170.2, "upper": 1230.4 },
      "trajectory": [{ "date": "...", "median": ..., "lower": ..., "upper": ... }, ...],
      "series": [{ "date": "...", "median": ..., "spot_price": ...}, ...]   // convenience for plotting
    }
    ```
  - If the target date is inside the observed range, the API returns the actual spot_price and lower/upper = null.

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
- upload and combine behaviour;
- model/config plumbing and deterministic outputs;
- data loader fallbacks.

### Frontend (.NET)

```
cd frontend-tests
dotnet test
```

Tests include:
- **IntegrationTests.cs** - boots a real backend (via BackendHost) and runs upload -> train -> predict -> parse;
- Parser and charting tests;
- ViewModel and command enable/disable logic.

> If Conda or uvicorn aren’t available the integration test marks itself inconclusive. Unit tests still run fine.

---

## Data and Configuration

- **Runtime data:** backend/app/data/  
  - The last combined dataset is written as combined_data.csv.  
  - Each combine also writes a unique snapshot (combined_data_<uuid>.csv).

- **Test data:** frontend/CommodityPredictorUI.Tests/TestData/ and backend/tests/testdata/  
  - The repo includes **27 mock CSVs** to can use for local testing.

- **Model settings:** backend/config/models.json
  - Defines hyperparameters for **qrf** and **xgb** and seeds for determinism.  
  - Required keys include lags, rolling_window, and model specific parameters.

---

## Troubleshooting

- **Conda not found in path**  
  Install Anaconda and restart shell/Visual Studio.

- **Port 8000 already in use**  
  Stop the conflicting process or change the port in BackendHost.cs and the manual uvicorn command.

- **Dataset not found when training**  
  Upload CSVs first.

- **Forecast looks empty**  
  Ensure the target date is greater than (or less then if returning in sample) the range in the combined CSV and that PredictionParser can parse the date format (ISO required).

---
# CommodityPredictor – WPF Frontend + FastAPI Backend

A full-stack application for predicting commodity prices using a **modular Python/FastAPI backend** with machine learning and a **modern WPF C# frontend** for visualisation.

---

## Overview

- **Frontend**: WPF (.NET 8), MVVM skeleton
  - Single view: **AnalysisView** (upload CSV -> train QRF -> predict by date)
  - Base building blocks: 'BaseVM' (INotifyPropertyChanged) and 'BaseUI' (ICommand)
- **Backend**: FastAPI (runs separately)
  - Endpoints used: '/upload/', '/train/?model_name=qrf', '/predict/?model_name=qrf&date=YYYY-MM-DD'

---

## Project Structure

```
CommodityPredictor/
│
├── backend/
│   ├─ app/
│   │  ├─ routes/                # API endpoints
│   │  │  ├─ predict.py
│   │  │  ├─ train.py
│   │  │  └─ upload.py
│   │  ├─ models/                # ML models
│   │  │  └─ qrf_model.py
│   │  ├─ services/              # Business logic
│   │  │  ├─ combine_service.py
│   │  │  └─ model_manager.py
│   │  ├─ utils/                 # Utility helpers
│   │  │  ├─ data_loader.py
│   │  │  └─ log_config.py
│   │  ├─ utils/                 # Local data storage - CSV and JSON
│   │  └─ app.py                 # FastAPI application entry point
│   │
│   ├─ tests/                    # CSV test data (temporary)
│   ├─ units/                    # Unit tests for API routes
│   │  └─ test_routes.py
│   ├─ environment.yml           # Conda environment definition
│   └─ logs/                     # Backend logs
│
├── frontend/
│   ├─ CommodityPredictor.sln    # Solution file (references both projects below)
│   ├─ CommodityPredictorUI/
│   │  ├─ CommodityPredictorUI.csproj
│   │  ├─ App.xaml
│   │  ├─ App.xaml.cs
│   │  ├─ AssemblyInfo.cs
│   │  ├─ Base/
│   │  │  ├─ BaseUI.cs
│   │  │  └─ BaseVM.cs
│   │  ├─ ViewModels/
│   │  │  └─ AnalysisVM.cs
│   │  └─ Views/
│   │     ├─ AnalysisView.xaml
│   │     └─ AnalysisView.xaml.cs
│   └─ CommodityPredictorUI.Tests/
│      ├─ CommodityPredictorUI.Tests.csproj
│      ├─ AnalysisVMTests.cs
│      ├─ BaseUITests.cs
│      └─ BaseVMTests.cs
│
├── .gitignore
└── README.md
```

---

## How to Run

### Backend (Python/FastAPI)

1. **Create and activate the environment:**
   ```
   conda env create -f environment.yml
   conda activate commodity-predictor
   ```

2. **Start the FastAPI server:**
   ```
   uvicorn app.app:app --reload
   ```

3. **Test API endpoints with cURL:**
   ```
   curl -F "files=@tests/test_data.csv" http://localhost:8000/upload/
   curl -X POST "http://localhost:8000/train/?model_name=qrf"
   curl -X POST "http://localhost:8000/predict/?model_name=qrf&date=2025-09-01"
   ```

---

### Frontend (C# WPF)

1. Open `CommodityPredictorUI.sln` in **Visual Studio**.
2. Build the project targeting **.NET 8**.
3. Run the app to upload data and view predictions from the backend.

---

## Key Features

- **Modular architecture** - backend is split into routes, services, models, and utils;
- **Quantile Random Forest (QRF)** - model implemented using scikit-learn;
- **Dynamic dataset handling** - uploaded CSVs are combined and tracked uniquely;
- **Unit tested** API routes for upload, training, and prediction;
- **Logging** with structured logs in logs/server.log;
- Can run **independently of the frontend** for testing or integration into other systems.

---

## Requirements

- **Backend:** Python 3.10+, FastAPI, pandas, scikit-learn, joblib
- **Frontend:** .NET 8 SDK
- Development tools: Visual Studio (frontend), VS Code (backend)

---

## Notes

- All datasets are uniquely stored to prevent overwrites.
- environment.yml ensures Python dependencies are reproducible.
- Unit tests are located in backend/units and use test CSVs from backend/tests.
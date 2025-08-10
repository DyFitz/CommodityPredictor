# CommodityPredictor

A full-stack application for predicting commodity prices using a **modular Python/FastAPI backend** with machine learning and a **modern WPF C# frontend** for visualisation.

---

## Project Structure

```
CommodityPredictor/
├── backend/
│   ├── app/
│   │   ├── routes/          # API endpoints (upload, train, predict)
│   │   ├── models/          # Machine learning models (e.g., QRF)
│   │   ├── services/        # Business logic (model manager, CSV combiner)
│   │   ├── utils/           # Utility helpers (logging, data loading)
│   │   └── app.py           # FastAPI application entry point
│   │
│   ├── tests/               # CSV test data
│   ├── units/               # Unit tests for API routes
│   ├── environment.yml      # Conda environment definition
│   └── logs/                # Backend logs
│
├── frontend/
│   └── CommodityPredictorUI/   # WPF C# .NET 8 desktop application
│       ├── MainWindow.xaml     # UI layout
│       ├── MainWindow.xaml.cs  # UI logic & API connection
│       └── *.csproj, .sln      # Project files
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
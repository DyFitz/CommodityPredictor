A full stack application that predicts commodity prices using ML on the backend and visualises results with a modern WPF desktop front-end.

```
CommodityPredictor/
├── backend/
│   ├── data/                 # Sample test data (CSV)
│   ├── server.log            # Logs for debugging
│   ├── main.py               # FastAPI server
│   ├── train_model.py        # Model training logic
│   ├── model.pkl             # Saved machine learning model
│   ├── environment.yaml      # Python requirements
│   └── uploaded_data.csv     # Latest user uploaded CSV file
│
├── frontend/
│   └── CommodityPredictorUI/    # WPF C# .NET 8 desktop app
│       ├── MainWindow.xaml      # UI layout
│       ├── MainWindow.xaml.cs   # UI logic & API connection
│       └── *.csproj, .sln       # Project files
│
├── .gitignore
└── README.md
```


## How to run

### Backend (Python/FastAPI)
1. Create environment:
   ```
   conda env create -f environment.yaml
   conda activate commodity-predictor
   ```

2. Start the server:
   ```
   uvicorn main:app --reload
   ```

3. Test with:
   ```
   curl -X POST http://localhost:8000/predict ...
   ```

### Frontend (C# WPF)
1. Open `CommodityPredictorUI.sln` in **Visual Studio**.
2. Build the project (.NET 8, WPF).
3. Run the app to upload data and view predictions.

---

## Key Features

- Upload CSV files with commodity data.
- Predict future values using a trained machine learning model.
- Clean logs stored at `backend/server.log`.

---

## Requirements

- **Backend**: Python 3.10+, FastAPI, scikit-learn, pandas
- **Frontend**: .NET 8 SDK
- Visual Studio (for frontend), VS Code (for backend)

---

## Notes

- `server.log` captures all backend events.
- `environment.yaml` ensures reproducibility of Python dependencies.

---
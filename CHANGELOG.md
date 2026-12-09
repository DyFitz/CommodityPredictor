# Changelog

Changes made after the dissertation was submitted. The submitted code is tagged `v1.0-dissertation`.
Each entry gives the reason for the change. The design is unchanged: the same WPF app, FastAPI backend,
two models and screens.

## 1.1.0

**Retrain both models after updating.** Model files saved by the submitted version will not load reliably
with the new libraries, and the models themselves have changed (see "Forecast fixes").

### Install and run

- **Dependencies updated.** Python 3.10 is end of life, so the Conda environment now uses Python 3.12 with
  current releases of pandas, NumPy, scikit-learn, XGBoost, FastAPI and the rest. Versions are ranges that stop
  before the next major release. `pytest` and `python-multipart` (needed for uploads) are now listed, and
  `quantile-forest` is new (see below).
- **conda-forge only.** The Anaconda "defaults" channel was removed from `environment.yml`, because it needs a
  paid licence at larger companies. XGBoost is pinned to its CPU build so PCs with an NVIDIA driver do not
  download the much larger CUDA build.
- **`backend/requirements.txt` added** for people who use pip instead of Conda.
- **.NET 10.** Both projects now target `net10.0-windows`; .NET 8 went out of support on 10 November 2026.
- **Deprecated pandas calls replaced** (`dayofyear` and `dayofweek` with `day_of_year` and `day_of_week`).
- **MIT licence added**, so others may reuse the code.

### Forecast fixes

These change the numbers the app produces. Figures are from a rolling-origin backtest on the bundled mock
soybean series: 12 forecast start dates, each model retrained at every start with the settings in
`models.json` and only the data before that date. "Before" is the submitted code on Python 3.10; "after" is
this version on Python 3.12. A well-calibrated 90% band should hold the real price about 90% of the time.

| Measure | Before | After |
| --- | --- | --- |
| XGBoost in-sample error of the median (mean absolute) | 130.6 | 2.3 |
| XGBoost forecast error 1 day ahead (repeating yesterday's price: 4.9) | 185.8 | 4.6 |
| XGBoost forecast error 30 days ahead (repeating the last price: 24.5) | 214.1 | 32.4 |
| QRF 90% band held the real price: 1 / 7 / 30 / 60 / 90 days ahead | 67% / 50% / 17% / 17% / 17% | 100% / 100% / 92% / 92% / 83% |
| XGBoost 90% band held the real price: 1 / 7 / 30 / 60 / 90 days ahead | 58% / 67% / 58% / 33% / 33% | 92% / 100% / 92% / 100% / 83% |

With only 12 start dates, each percentage moves in steps of about 8 points, so treat them as rough.

- **Calibrated forecast bands (new: `app/models/calibration.py`).** Forecasts step forward one day at a time and
  feed each median back in as if it were the real price, so each day's band only reflected one day of
  uncertainty and stayed flat even 90 days out. Training now measures how far the median actually missed on
  the last year of data, at each horizon from 1 to 90 steps, using copies of the model trained only on earlier
  data (split conformal calibration). The 5th and 95th percentiles of those misses become the band, which
  widens with the horizon; beyond 90 steps it keeps widening with the square root of time. The models and
  their medians are unchanged. Training takes longer as a result: about 20 seconds for XGBoost and
  1.5 minutes for QRF on the sample data. Short-range bands are on the cautious side (wider than needed),
  because the model copies used for calibration have not seen the most recent prices.
- **The rolling-average input leaked the answer.** The 30-day rolling average used as an input included the
  price being predicted, so during training the model could partly read off the answer, while forecasts
  (which cannot know it) built the average from earlier prices only. It now uses the previous 30 prices.
- **XGBoost now uses its built-in quantile loss** (`reg:quantileerror`). The custom pinball objective described
  in the dissertation (§3.3.1) used a constant second derivative of 1, so each tree could move a prediction
  only a tiny amount and the median stayed near one level (1,264 to 1,324, against prices of 1,066 to 1,675).
- **QRF is now a true quantile regression forest**, using the `quantile-forest` package. The submitted model
  took quantiles across the trees' average predictions, which measures how much the trees disagree rather
  than how far prices scatter, so its intervals were far too narrow. The fix makes the code match the
  dissertation's description of a QRF. A 90-day QRF forecast now takes about 12 seconds on a 2-core machine,
  against about 5 before.
- **Feature columns are checked.** Forecasting used to adopt the column order of whatever data it was given,
  so a CSV with reordered columns silently changed the forecast. The trained order is now kept, and data whose
  columns differ from training is refused with a message asking for a retrain.
- **Intervals are always ordered.** Each forecast step now guarantees lower ≤ median ≤ upper, as the
  dissertation describes, and a missing quantile is an error instead of a blank value.
- **Business-day data steps by business day.** Forecasts used to step one calendar day at a time even when the
  data had no weekends, which put lags out of step and forecast weekends. The step now follows the training
  data: calendar days for daily data (as in the bundled sample) and business days for weekday-only data.
- **Far-off dates are refused.** A forecast steps one day at a time, so a date years ahead could freeze the
  backend for minutes. Dates more than 366 days after the data are now refused with the latest allowed date.

### Data and API fixes

- **Repeated dates no longer multiply rows.** When a file had the same date twice, the merge produced extra
  rows (two 3-row files over 2 dates became 5 rows). Each file now keeps its last row per date, and the upload
  response lists a warning for each file affected.
- **Clear messages for bad dates.** An unreadable date now names the file, row, column and value, for example
  "File prices.csv, row 3 (counting the header as row 1), column 'date': cannot read '31/31/2025' as a date".
  One of the dissertation's testers asked for this.
- **The backend stays responsive.** The upload, train and predict routes were `async` functions doing slow work,
  which blocked every other request. They are now plain functions that FastAPI runs on a worker thread.
- **One data folder.** Uploads were saved relative to the folder the backend was started from, but read relative
  to the code, so starting it from another folder split the data in two. Both now use `backend/app/data`, set in
  the new `app/utils/paths.py`. The upload response now returns the full path of the combined file.
- **Clearer "no model" message:** "No trained qrf model found. Train it first, then predict."

### App fixes

- **Errors are shown, not hidden.** Every backend error used to appear as "Cannot reach the backend". The app
  now shows the backend's own explanation in the status bar, for example the bad-date message above.
- **Requests time out.** The HTTP client had no time-out, so a stalled backend hung the app. It now gives up
  after 5 minutes.
- **Missing upload files are reported** instead of being skipped silently, and an unreadable forecast is
  reported instead of showing an empty chart.
- **Conda set-up could hang.** The launcher redirected the output of `conda env create` without reading it, so a
  long install could fill the pipe and stall until the 30-minute time-out. Output is now read as it arrives.
- **Conda not on the PATH.** The launcher now also looks for Conda through `CONDA_EXE` and the usual Miniforge,
  Miniconda and Anaconda folders, and handles install paths that contain spaces.
- **Wrong program mistaken for the backend.** Any program answering on port 8000 used to count as the backend.
  The health check now requires this app's API title, and a clear message appears if the port is taken
  (checked from Windows' list of listening ports, without opening a connection).
- **The backend kept running after the app closed.** The app stopped the backend from an `async void` exit
  handler, so Windows could close the app before the stop finished. The backend then ran on in the background,
  and the next launch reused it, still running the old code. The app now ends the backend (and the Python
  process under `conda run`) synchronously when it closes.
- **Text encoding.** `AnalysisViewModel.cs` and `ViewModelBase.cs` were saved in Windows-1252; both are now UTF-8.

### Tests

- **Tests no longer touch real files.** A test run used to add uploaded files to `backend/app/data`, overwrite
  `combined_data.csv` and write models into `backend/app/models`. Tests now write to a temporary folder that is
  deleted afterwards, and use a fixed date instead of today's date.
- **18 new tests** in `backend/tests/test_fixes_since_submission.py`, one or more per fix above. Nine of the first
  fourteen were checked to fail on the submitted code, so they guard against the original bugs returning.

### Documentation

- README: "Since submission" and "Known limitations" sections, new requirements, Miniforge instructions, the
  correct `dotnet test` folder, and updated troubleshooting.

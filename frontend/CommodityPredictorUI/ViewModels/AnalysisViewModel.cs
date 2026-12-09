/*
 * ViewModel backing the analysis screen. Coordinates backend calls and chart updates.
 *
 *  - Exposes bindable state for the UI (status text, busy flags, selected model/date).
 *  - Provides three async commands:
 *      - UploadCommand -> open file picker and post CSVs to backend (/upload)
 *      - TrainCommand -> trigger training for the selected model (/train/{model})
 *      - PredictCommand -> request forecast for a date and update the chart (/predict/{model}/{date})
 *  - Owns an OxyPlot PlotModel and its attached series. ChartBuilder repopulates them from DTOs.
 *  - Boots the backend in the background (via App.BackendReady) and toggles readiness flags.
 *
 *  - MVVM: UI talks to this ViewModel via bindings and ICommand only.
 *  - Commands are disabled automatically while busy and until the backend reports ready.
 *  - Predict validates the date strictly as yyyy-mm-dd before calling the backend.
 *  - Errors are caught and surfaced through a Status message - details go to Debug.
 */

using CommodityPredictorUI.Services;
using CommodityPredictorUI.Framework;
using CommodityPredictorUI.Charting;
using Microsoft.Win32;
using OxyPlot;
using OxyPlot.Series;
using System.Windows.Input;

namespace CommodityPredictorUI.ViewModels
{
    public sealed class AnalysisViewModel : ViewModelBase
    {
        // Backend abstraction injected for testability - default contructor supplies the client
        private readonly IBackendClient _api;

        // Backing variables for the bindable properties
        private bool _isBusy;
        private bool _isBackendReady;
        private string _status = "Ready";
        private string _predictionDate = "";
        private string _modelName = "";

        // Chart elements held as variables to refresh series efficiently without rebuilding the model
        private PlotModel _chart = null!;
        private LineSeries _observedLine = null!;
        private LineSeries forecastLine = null!;
        private AreaSeries _intervalBand = null!;

        // List, the default constructor selects the first model if available
        public IReadOnlyList<string> AvailableModels { get; } = new[] { "qrf", "xgb" };
        public AnalysisViewModel() : this(new BackendClient()) 
        {
            // Initialise selection so Train/Predict can enable when backend is ready
            ModelName = AvailableModels.FirstOrDefault() ?? "";
        }

        // Secondary constructor allows unit tests to inject a mock API
        internal AnalysisViewModel(IBackendClient api)
        {
            _api = api ?? throw new ArgumentNullException(nameof(api));

            // Async commands are enabled only when backend is ready and not busy
            UploadCommand = new RelayCommand(async _ => await DoUploadAsync(), _ => IsBackendReady && !IsBusy);
            TrainCommand = new RelayCommand(async _ => await DoTrainAsync(), _ => IsBackendReady && !IsBusy && !string.IsNullOrWhiteSpace(ModelName));
            PredictCommand = new RelayCommand(async _ => await DoPredictAsync(), _ => IsBackendReady && !IsBusy && IsIsoDate(PredictionDate));

            // Create the chart and hold references to its series for fast refresh
            Chart = ChartFactory.CreateDefaultModel(out _observedLine, out forecastLine, out _intervalBand);

            // Kick off backend startup without blocking the UI - updates flags/status on completion
            _ = DoBackendAsync();
        }

        // Plot model bound to the view - updated by ChartBuilder
        public PlotModel Chart
        {
            get => _chart;
            private set => SetProperty(ref _chart, value);
        }

        // True while an operation (HTTP call or file dialog) is in progress
        public bool IsBusy
        {
            get => _isBusy;
            private set
            {
                // When busy state flips the commands can check CanExecute
                if (SetProperty(ref _isBusy, value))
                    CommandManager.InvalidateRequerySuggested();
            }
        }

        // True once the backend has started and responds to health checks
        public bool IsBackendReady
        {
            get => _isBackendReady;
            private set
            {
                if (SetProperty(ref _isBackendReady, value))
                    CommandManager.InvalidateRequerySuggested();
            }
        }

        // Readable status line for the UI
        public string Status
        {
            get => _status;
            private set => SetProperty(ref _status, value);
        }

        // Date string bound to an input - must be yyyy-mm-dd to enable Predict
        public string PredictionDate
        {
            get => _predictionDate;
            set
            {
                if (SetProperty(ref _predictionDate, value))
                    CommandManager.InvalidateRequerySuggested();
            }
        }

        // Selected model name (e.g., "qrf") trims whitespace on set
        public string ModelName
        {
            get => _modelName;
            set
            {
                var v = string.IsNullOrWhiteSpace(value) ? "" : value.Trim();
                if (SetProperty(ref _modelName, v))
                    CommandManager.InvalidateRequerySuggested();    // Train/Predict availability may change
            }
        }

        // Commands bound in XAML
        public RelayCommand UploadCommand { get; }
        public RelayCommand TrainCommand { get; }
        public RelayCommand PredictCommand { get; }


        /// <summary>
        /// Starts the backend (via App.BackendReady) and updates readiness flags and status text.
        /// Runs on the UI thread - the awaited task itself handles background work.
        /// </summary>
        private async Task DoBackendAsync()
        {
            Status = "Starting backend…";
            var ok = await App.BackendReady;
            IsBackendReady = ok;
            Status = ok ? "Backend ready." : "Backend failed to start.";
        }

        /// <summary>
        /// Opens a file picker for CSVs, uploads them to the backend, and updates Status.
        /// </summary>
        private async Task DoUploadAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Select CSV files to upload.";

                var dlg = new OpenFileDialog
                {
                    Filter = "CSV Files (*.csv)|*.csv",
                    Multiselect = true,
                    Title = "Select CSV files"
                };

                if (dlg.ShowDialog() != true)
                {
                    Status = "Upload canceled.";
                    return;
                }

                Status = "Uploading...";
                await _api.UploadAsync(dlg.FileNames, dedup: true);

                Status = "Upload complete.";
            }
            catch (Exception ex)
            {
                Status = "Upload error: " + ex.Message;   // show the backend's explanation
                System.Diagnostics.Debug.WriteLine("[Upload] " + ex);
            }
            finally { IsBusy = false; }
        }

        /// <summary>
        /// Triggers model training on the backend and reports progress via Status.
        /// </summary>
        private async Task DoTrainAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Training model: " + ModelName + " (including interval calibration - this can take a couple of minutes).";

                await _api.TrainAsync(ModelName);

                Status = "Training complete.";
            }
            catch (Exception ex)
            {
                Status = "Training error: " + ex.Message;   // show the backend's explanation
                System.Diagnostics.Debug.WriteLine("[Train] " + ex);
            }
            finally { IsBusy = false; }
        }

        /// <summary>
        /// Validates the date, requests a prediction, and refreshes the chart with the result.
        /// </summary>
        private async Task DoPredictAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Validating date...";

                if (!IsIsoDate(PredictionDate))
                {
                    Status = "Enter date as YYYY-MM-DD.";
                    return;
                }

                Status = "Requesting prediction...";

                // API returns DTO with History + Forecast. ChartBuilder maps them into the series
                var dto = await _api.PredictAsync(ModelName, PredictionDate);

                ChartBuilder.RefreshChart(Chart, _observedLine, forecastLine, _intervalBand, dto);

                Status = "Prediction received.";
            }
            catch (Exception ex)
            {
                Status = "Prediction error: " + ex.Message;   // show the backend's explanation
                System.Diagnostics.Debug.WriteLine("[Predict] " + ex);
            }
            finally { IsBusy = false; }
        }

        /// <summary>
        /// Strict ISO date check used to gate PredictCommand (yyyy-mm-dd only).
        /// </summary>
        private static bool IsIsoDate(string value) =>
            DateTime.TryParseExact(value, "yyyy-MM-dd", null,
                System.Globalization.DateTimeStyles.None, out _);
    }
}
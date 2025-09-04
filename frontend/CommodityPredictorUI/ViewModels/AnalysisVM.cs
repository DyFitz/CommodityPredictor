/*
 * The ViewModels file that backs the single analysis window (for now). It exposes properties
 * and commands that the XAML binds to. It works by allowing users to upload one or more CSVs
 * to the FastAPI backend, triggers training for a chosen model (in this case defaults to QRF
 * since that's the only one available, sends a prediction request for a given ISO date (easier
 * for integration with CSV downloads, will add in an easier date format or tool later), and
 * stores the raw JSON payload returned by the predict function for display.
 * 
 * Design:
 *      - MVVM friendly as the UI is integrated with this class via data binding and ICommand,
 *      not directly;
 *      - Minimal dependencies, just HttpClient and a file dialog for uploads;
 *      - Safe async commands for added protection.
 *      
 * Future design will remove the API routes out of this file and into a separate API route
 * dedicated folder in the directory for a more modular, MVVM approach that includes encapsulation
 * and modular extensibility.
 * 
*/

/*
 * ViewModel for the Analysis window.
 * Keeps existing public surface (properties/commands/method names) identical.
 */
using CommodityPredictorUI.Base;
using CommodityPredictorUI.Charting;
using CommodityPredictorUI.Serialization;
using Microsoft.Win32;
using OxyPlot;
using OxyPlot.Axes;
using OxyPlot.Legends;
using OxyPlot.Series;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Text.RegularExpressions;
using System.Windows.Input;

namespace CommodityPredictorUI.ViewModels
{
    // Sealed as it won't be subclassed
    public sealed class AnalysisVM : BaseVM
    {
        // One shared HttpClient for the whole app as sockets are
        // reused and it avoids exhausting ports. The base address
        // aligns with the one running on the FastAPI backend.
        private static readonly HttpClient Http = new HttpClient
        {
            BaseAddress = new Uri("http://127.0.0.1:8000")
        };

        // Backing fields for the bindable properties
        private bool _isBusy;
        private string _status = "Ready";
        private string _dateInput = "";
        private string _selectedModel = "";

        private PlotModel _chart;

        // Constructor to wire up commands - XAML buttons is also bound to these
        public AnalysisVM()
        {
            // async lambdas call private methods and tell the program what to run
            UploadCommand = new BaseUI(async _ => await DoUploadAsync(), _ => !IsBusy);
            TrainCommand = new BaseUI(async _ => await DoTrainAsync(), _ => !IsBusy);
            PredictCommand = new BaseUI(async _ => await DoPredictAsync(), _ => !IsBusy && IsIsoDate(DateInput));

            InitChart();
        }
        public PlotModel Chart
        {
            get => _chart;
            private set => SetProperty(ref _chart, value);
        }

        // Series kept as fields so we can clear/fill efficiently
        private readonly LineSeries _observedSeries = new()
        {
            Title = "Observed",
            StrokeThickness = 2
        };

        private readonly LineSeries _medianSeries = new()
        {
            Title = "Median",
            StrokeThickness = 2
        };

        private readonly AreaSeries _intervalSeries = new()
        {
            Title = "5–95% interval",
            StrokeThickness = 1,
            // semi-transparent sky blue
            Fill = OxyColor.FromArgb(60, OxyColors.SkyBlue.R, OxyColors.SkyBlue.G, OxyColors.SkyBlue.B)
        };

        // True while HTTP call or file dialog is active.
        // When this changes WPF checks CanExecute so button clicking is either enabled or disabled.
        public bool IsBusy
        {
            get => _isBusy;
            private set
            {
                if (SetProperty(ref _isBusy, value))
                    CommandManager.InvalidateRequerySuggested();
            }
        }

        // For the status message shown under the button
        public string Status
        {
            get => _status;
            private set => SetProperty(ref _status, value);
        }

        // Date entered must be ISO (YYYY-MM-DD).
        // When it changes the prediction can be revaluated.
        public string DateInput
        {
            get => _dateInput;
            set
            {
                if (SetProperty(ref _dateInput, value))
                    CommandManager.InvalidateRequerySuggested();
            }
        }

        // Will be changed once a new model is added
        public string SelectedModel
        {
            get => _selectedModel;
            set
            {
                var v = string.IsNullOrWhiteSpace(value) ? "" : value.Trim();
                SetProperty(ref _selectedModel, v);
            }
        }

        // Commands the view binds to. Using BaseUI directly is fine for this basic working model
        public BaseUI UploadCommand { get; }
        public BaseUI TrainCommand { get; }
        public BaseUI PredictCommand { get; }

        // Opens a file picker, posts CSVs to /upload and updates Status
        private async Task DoUploadAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Select CSV files to upload.";

                // Multiselect is on to accept 1-to-many CSVs
                var dlg = new OpenFileDialog
                {
                    Filter = "CSV Files (*.csv)|*.csv",
                    Multiselect = true,
                    Title = "Select CSV files"
                };

                // User cancel output
                if (dlg.ShowDialog() != true)
                {
                    Status = "Upload canceled.";
                    return;
                }

                // Build a multipart/form-data payload where each file is named "files"
                Status = "Uploading...";
                using var form = new MultipartFormDataContent();
                foreach (var path in dlg.FileNames)
                {
                    if (!File.Exists(path)) continue;
                    form.Add(new StreamContent(File.OpenRead(path)), "files", Path.GetFileName(path));
                }

                // POST "/upload/?dedup=true" this matches the FastAPI route on the backend
                using var resp = await Http.PostAsync("/upload?dedup=true", form).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                Status = "Upload complete.";
            }
            catch (Exception ex)
            {
                Status = "Upload error.";
                System.Diagnostics.Debug.WriteLine("[Upload] " + ex);
            }
            finally { IsBusy = false; }
        }

        // Calls /train for the selected model and updates Status
        private async Task DoTrainAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Training model: " + SelectedModel + ".";

                var url = "/train/" + Uri.EscapeDataString(SelectedModel);

                // No body required by the backend  POST with null content
                using var resp = await Http.PostAsync(url, content: null).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                Status = "Training complete.";
            }
            catch (Exception ex)
            {
                Status = "Training error.";
                System.Diagnostics.Debug.WriteLine("[Train] " + ex);
            }
            finally { IsBusy = false; }
        }

        // Validates the date, calls /predict and pretty prints the JSON for display
        private async Task DoPredictAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Validating date...";

                // Check for ISO format, backend also checks this
                if (!IsIsoDate(DateInput))
                {
                    Status = "Enter date as YYYY-MM-DD.";
                    return;
                }

                Status = "Requesting prediction...";

                // Example would be /predict/?model_name=qrf&date=2025-09-01 (date the only variable here)
                var url = "/predict/" + Uri.EscapeDataString(SelectedModel) + "/" + Uri.EscapeDataString(DateInput);

                string raw = null!;
                for (int attempt = 1; attempt <= 2; attempt++)
                {
                    try
                    {
                        using var resp = await Http.GetAsync(url).ConfigureAwait(false);
                        resp.EnsureSuccessStatusCode();
                        raw = await resp.Content.ReadAsStringAsync().ConfigureAwait(false);
                        break;
                    }
                    catch (HttpRequestException ex) when (attempt == 1)
                    {
                        System.Diagnostics.Debug.WriteLine("[Predict] transient error, retrying once: " + ex.Message);
                        await Task.Delay(200);
                    }
                }

                if (string.IsNullOrEmpty(raw))
                {
                    Status = "Prediction error.";
                    return;
                }

                UpdateChartFromPredictionJson(raw);
            }
            catch (Exception ex)
            {
                Status = "Prediction error.";
                System.Diagnostics.Debug.WriteLine("[Predict] " + ex);
            }
            finally { IsBusy = false; }
        }

        // ISO date check used above. Avoids DateTime parsing issues and keeps it predictable (backend will reject the wrong format)
        private static bool IsIsoDate(string value) =>
            DateTime.TryParseExact(value, "yyyy-MM-dd", null,
                System.Globalization.DateTimeStyles.None, out _);

        // Chart setup: axes, legend, and series order
        private void InitChart()
        {
            Chart = new PlotModel { Title = "Commodity Price Forecast" };

            // Axes
            Chart.Axes.Add(new DateTimeAxis
            {
                Position = AxisPosition.Bottom,
                Title = "Date",
                StringFormat = "yyyy-MM-dd",
                MajorGridlineStyle = LineStyle.Solid,
                MinorGridlineStyle = LineStyle.Dot
            });

            Chart.Axes.Add(new LinearAxis
            {
                Position = AxisPosition.Left,
                Title = "Price",
                MajorGridlineStyle = LineStyle.Solid,
                MinorGridlineStyle = LineStyle.Dot
            });

            // Legend (OxyPlot)
            Chart.Legends.Add(new Legend { LegendPosition = LegendPosition.RightTop });

            // Attach series in desired order: band, observed, median
            Chart.Series.Add(_intervalSeries);
            Chart.Series.Add(_observedSeries);
            Chart.Series.Add(_medianSeries);

            Chart.InvalidatePlot(false);
        }

        // Parse JSON and refresh series
        private void UpdateChartFromPredictionJson(string rawJson)
        {
            try
            {
                // Convert raw JSON -> strongly typed DTO
                var dto = PredictionParser.Parse(rawJson);
                ChartSeriesBuilder.RefreshChart(Chart, _observedSeries, _medianSeries, _intervalSeries, dto);

                System.Diagnostics.Debug.WriteLine(
                    $"[Chart] obs={_observedSeries.Points.Count}, med={_medianSeries.Points.Count}, bandU={_intervalSeries.Points.Count}");
                Status = "Prediction received.";
            }
            catch (Exception ex)
            {
                Status = "Prediction error.";
                System.Diagnostics.Debug.WriteLine("[Chart] Parse/update error: " + ex);
            }
        }
    }
}
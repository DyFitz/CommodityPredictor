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

using CommodityPredictorUI.Base;
using Microsoft.Win32;
using System;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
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
        private string _selectedModel = "qrf";
        private string _predictionJson = "";

        // Constructor to wire up commands - XAML buttons is also bound to these
        public AnalysisVM()
        {
            // async lambdas call private methods and tell the program what to run
            UploadCommand = new BaseUI(async _ => await DoUploadAsync(), _ => !IsBusy);
            TrainCommand = new BaseUI(async _ => await DoTrainAsync(), _ => !IsBusy);
            PredictCommand = new BaseUI(async _ => await DoPredictAsync(), _ => !IsBusy && IsIsoDate(DateInput));
        }

        // True while HTTP call or file dialog is active.
        // When this changes WPF checks CanExecute so button clicking is either enabled or disabled.
        public bool IsBusy
        {
            get => _isBusy;
            private set
            {
                if (SetProperty(ref _isBusy, value))
                {
                    CommandManager.InvalidateRequerySuggested();
                }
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
                {
                    CommandManager.InvalidateRequerySuggested();
                }
            }
        }

        // Model name sent to the backend. Defaults to "qrf" for now since it's all that's available.
        // Will be changed/removed once new model(s) is/are added.
        public string SelectedModel
        {
            get => _selectedModel;
            set
            {
                var v = string.IsNullOrWhiteSpace(value) ? "qrf" : value.Trim();
                SetProperty(ref _selectedModel, v);
            }
        }

        // Raw JSON returned by /predict python function
        public string PredictionJson
        {
            get => _predictionJson;
            private set => SetProperty(ref _predictionJson, value);
        }

        // Commands the view binds to. Using BaseUI directly is fine for this basic working model
        public BaseUI UploadCommand 
        { 
            get; 
        }
        public BaseUI TrainCommand 
        { 
            get; 
        }
        public BaseUI PredictCommand 
        { 
            get; 
        }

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

                // POST /upload/?dedup=false — this matches the FastAPI route on the backend
                using var resp = await Http.PostAsync("/upload/?dedup=false", form).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                Status = "Upload complete.";
            }
            catch (Exception ex)
            {
                Status = "Upload error.";
                System.Diagnostics.Debug.WriteLine("[Upload] " + ex);
            }
            finally
            {
                IsBusy = false;
            }
        }

        // Calls /train for the selected model and updates Status
        private async Task DoTrainAsync()
        {
            try
            {
                IsBusy = true;
                Status = "Training model: " + SelectedModel + "...";

                // /train/?model_name=qrf in this case since there is only one model available
                var url = "/train/?model_name=" + Uri.EscapeDataString(SelectedModel);

                // No body required by the backend — POST with null content
                using var resp = await Http.PostAsync(url, content: null).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                Status = "Training complete.";
            }
            catch (Exception ex)
            {
                Status = "Training error.";
                System.Diagnostics.Debug.WriteLine("[Train] " + ex);
            }
            finally
            {
                IsBusy = false;
            }
        }

        // Validates the date, calls /predict and pretty prints the JSON for display
        private async Task DoPredictAsync()
        {
            try
            {
                IsBusy = true;
                PredictionJson = ""; // Clear any previous result
                Status = "Validating date...";

                // Check for ISO format, backend also checks this
                if (!IsIsoDate(DateInput))
                {
                    Status = "Enter date as YYYY-MM-DD.";
                    return;
                }

                Status = "Requesting prediction...";

                // Example would be /predict/?model_name=qrf&date=2025-09-01 (date the only variable here)
                var url = "/predict/?model_name=" + Uri.EscapeDataString(SelectedModel) +
                          "&date=" + Uri.EscapeDataString(DateInput);

                using var resp = await Http.PostAsync(url, content: null).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                // Raw JSON format shown
                var raw = await resp.Content.ReadAsStringAsync().ConfigureAwait(false);
                PredictionJson = TryPretty(raw);
                Status = "Prediction received.";
            }
            catch (Exception ex)
            {
                Status = "Prediction error.";
                System.Diagnostics.Debug.WriteLine("[Predict] " + ex);
            }
            finally
            {
                IsBusy = false;
            }
        }

        // ISO date check used above. Avoids DateTime parsing issues and keeps it predictable (backend will reject the wrong format)
        private static bool IsIsoDate(string value)
        {
            if (string.IsNullOrWhiteSpace(value))
            {
                return false;
            }
            if (value.Length != 10)
            {
                return false;
            }

            return char.IsDigit(value[0]) &&
                   char.IsDigit(value[1]) &&
                   char.IsDigit(value[2]) &&
                   char.IsDigit(value[3]) &&
                   value[4] == '-' &&
                   char.IsDigit(value[5]) &&
                   char.IsDigit(value[6]) &&
                   value[7] == '-' &&
                   char.IsDigit(value[8]) &&
                   char.IsDigit(value[9]);
        }

        // Indents the JSON for readability, if it's not JSON (it should always be) then return the original string
        private static string TryPretty(string json)
        {
            try
            {
                using var doc = JsonDocument.Parse(json);
                var options = new JsonWriterOptions 
                { 
                    Indented = true,
                    // Stops unusual characters causing errors with the formatter
                    Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
                };
                using var stream = new MemoryStream();
                using (var writer = new Utf8JsonWriter(stream, options))
                {
                    doc.WriteTo(writer);
                }

                return Encoding.UTF8.GetString(stream.ToArray());
            }
            catch
            {
                // Returns the string even if it isn't in JSON format
                return json ?? "";
            }
        }
    }
}
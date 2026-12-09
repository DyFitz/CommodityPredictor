/*
 * Thin HTTP client used by the UI to communicate with the Python backend.
 *
 *  - UploadAsync(files): POSTs files as multipart/form-data to /upload with dedup.
 *  - TrainAsync(model): POSTs to /train/{model} to kick off training.
 *  - PredictAsync(...): GETs /predict/{model}/{isoDate}, parses JSON into a PredictionDto.
 *
 *  - Uses a single static HttpClient with:
 *      - BaseAddress = http://127.0.0.1:8000 (matches BackendHost launch settings)
 *      - Timeout = 5 minutes (long enough for training, short enough that a stalled backend is noticed)
 *  - SendAsync wrapper centralises:
 *      - Turning error responses into exceptions that carry the backend's own "detail" message
 *      - Mapping TaskCanceledException (without external cancellation) -> TimeoutException
 *      - Mapping HttpRequestException -> InvalidOperationException with a helpful message
 *  - PredictAsync: if parsing fails, it throws with a readable message instead of
 *    silently returning an empty chart.
 */
using CommodityPredictorUI.Models;
using System.IO;
using System.Net.Http;
using System.Text.Json;


namespace CommodityPredictorUI.Services
{
    /// <summary>
    /// Explicit backend API surface used by the UI layer.
    /// </summary>
    internal interface IBackendClient
    {
        /// <summary>
        /// Uploads one or more CSV files to the backend.
        /// When <paramref name = "dedup"/> is true, the backend skips already seen content.
        /// </summary>
        Task UploadAsync(IEnumerable<string> filePaths, bool dedup = true, CancellationToken ct = default);

        /// <summary>
        /// Starts (or restarts) training of the named model.
        /// </summary>
        Task TrainAsync(string modelName, CancellationToken ct = default);

        /// <summary>
        /// Requests a prediction for the given model and ISO date (yyyy-mm-dd).
        /// Returns parsed history + forecast points for charting.
        /// </summary>
        Task<PredictionDto> PredictAsync(string modelName, string isoDate, CancellationToken ct = default);
    }

    /// <summary>
    /// Concrete HTTP client that calls the FastAPI/uvicorn backend hosted locally.
    /// </summary>
    internal sealed class BackendClient : IBackendClient
    {
        // Single shared HttpClient instance for the whole app:
        //  - avoids socket exhaustion
        //  - keeps BaseAddress and default settings in one place
        private static readonly HttpClient _httpClient = new HttpClient
        {
            BaseAddress = new Uri("http://127.0.0.1:8000"),
            // Long enough for training on a large dataset, but a stalled backend no longer hangs the app forever
            Timeout = TimeSpan.FromMinutes(5)
        };

        public BackendClient() { }

        /// <summary>
        /// Upload the given file paths (existing files only) as multipart/form-data to /upload.
        /// Optionally appends ?dedup=true to let the backend deduplicate on the server side.
        /// </summary>
        public async Task UploadAsync(IEnumerable<string> filePaths, bool dedup = true, CancellationToken ct = default)
        {
            if (filePaths is null) throw new ArgumentNullException(nameof(filePaths));

            // Say which files are missing instead of silently uploading the rest
            var paths = filePaths.ToList();
            var missing = paths.Where(path => !File.Exists(path)).ToList();
            if (missing.Count > 0)
                throw new FileNotFoundException("File not found: " + string.Join(", ", missing.Select(Path.GetFileName)));

            using var form = new MultipartFormDataContent();

            // Each file is streamed from local storage
            foreach (var path in paths)
            {
                var fileName = Path.GetFileName(path);
                var stream = File.OpenRead(path);   // StreamContent will dispose the stream when the form is disposed
                form.Add(new StreamContent(stream), "files", fileName);
            }

            // Build /upload URL with optional dedup query flag
            var url = "/upload" + (dedup ? "?dedup=true" : "");

            // Centralised send + status check + exception mapping
            using var response = await SendAsync(() => _httpClient.PostAsync(url, form, ct)).ConfigureAwait(false);
        }

        /// <summary>
        /// POST /train/{modelName} to trigger training on the backend.
        /// </summary>
        public async Task TrainAsync(string modelName, CancellationToken ct = default)
        {
            if (string.IsNullOrWhiteSpace(modelName))
                throw new ArgumentException("Model name is required.", nameof(modelName));

            var url = "/train/" + Uri.EscapeDataString(modelName);

            // Post with no body - backend uses the route parameter to select the model
            using var response = await SendAsync(() => _httpClient.PostAsync(url, content: null, ct)).ConfigureAwait(false);
        }

        /// <summary>
        /// GET /predict/{modelName}/{isoDate} and parse into a PredictionDto.
        /// Throws with a readable message if the payload cannot be parsed.
        /// </summary>
        public async Task<PredictionDto> PredictAsync(string modelName, string isoDate, CancellationToken ct = default)
        {
            if (string.IsNullOrWhiteSpace(isoDate))
                throw new ArgumentException("Date is required.", nameof(isoDate));

            // Allows modelName to be null/empty
            var url = "/predict/" + Uri.EscapeDataString(modelName ?? "") + "/" + Uri.EscapeDataString(isoDate);

            using var response = await SendAsync(() => _httpClient.GetAsync(url, ct)).ConfigureAwait(false);
            var raw = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);

            try
            {
                // Convert backend JSON to UI friendly DTO (history + forecast collections)
                return PredictionParser.Parse(raw);
            }
            catch (Exception ex)
            {
                // Corrupt or unexpected payload - report it rather than showing an empty chart
                throw new InvalidOperationException("The backend's forecast could not be read.", ex);
            }
        }

        /// <summary>
        /// Executes the provided HTTP operation, ensuring a successful status code and mapping
        /// common network/timeouts to more descriptive exceptions for the UI layer.
        /// An error response from the backend is turned into an exception carrying the
        /// backend's own explanation (FastAPI's "detail" field), so the user sees what went wrong.
        /// </summary>
        private static async Task<HttpResponseMessage> SendAsync(Func<Task<HttpResponseMessage>> op)
        {
            HttpResponseMessage response;
            try
            {
                response = await op().ConfigureAwait(false);
            }
            catch (TaskCanceledException ex) when (!ex.CancellationToken.IsCancellationRequested)
            {
                // Distinguish genuine client side timeouts from caller requested cancellations
                throw new TimeoutException("The request to the backend timed out.", ex);
            }
            catch (HttpRequestException ex)
            {
                // Only genuine connection failures reach here - error responses are handled below
                throw new InvalidOperationException("Cannot reach the backend. Is it running?", ex);
            }

            if (response.IsSuccessStatusCode) return response;

            // The backend answered with an error: read its explanation, then report it
            var body = await response.Content.ReadAsStringAsync().ConfigureAwait(false);
            var status = (int)response.StatusCode;
            response.Dispose();
            throw new InvalidOperationException(ErrorDetail(body) ?? $"The backend returned an error (HTTP {status}).");
        }

        /// <summary>
        /// Extracts FastAPI's "detail" from an error body. It is either a string, or a list of
        /// validation errors that each carry a "msg". Returns null if there is nothing readable.
        /// </summary>
        private static string? ErrorDetail(string body)
        {
            try
            {
                using var doc = JsonDocument.Parse(body);
                if (!doc.RootElement.TryGetProperty("detail", out var detail)) return null;

                if (detail.ValueKind == JsonValueKind.String) return detail.GetString();

                if (detail.ValueKind == JsonValueKind.Array)
                {
                    var messages = detail.EnumerateArray()
                        .Select(item => item.ValueKind == JsonValueKind.Object && item.TryGetProperty("msg", out var msg)
                                        ? msg.GetString() : item.ToString())
                        .Where(text => !string.IsNullOrWhiteSpace(text));
                    var joined = string.Join("; ", messages);
                    return joined.Length > 0 ? joined : null;
                }
                return detail.ToString();
            }
            catch (JsonException)
            {
                return null;
            }
        }
    }
}
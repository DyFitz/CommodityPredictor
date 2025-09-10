/*
 * Thin HTTP client used by the UI to communicate with the Python backend.
 *
 *  - UploadAsync(files): POSTs files as multipart/form-data to /upload with dedup.
 *  - TrainAsync(model): POSTs to /train/{model} to kick off training.
 *  - PredictAsync(...): GETs /predict/{model}/{isoDate}, parses JSON into a PredictionDto.
 *
 *  - Uses a single static HttpClient with:
 *      - BaseAddress = http://127.0.0.1:8000 (matches BackendHost launch settings)
 *      - Timeout = Infinite (per call methods handle time budgets)
 *  - SendAsync wrapper centralises:
 *      - EnsureSuccessStatusCode()
 *      - Mapping TaskCanceledException (without external cancellation) -> TimeoutException
 *      - Mapping HttpRequestException -> InvalidOperationException with a helpful message
 *  - PredictAsync: if parsing fails, it returns an empty PredictionDto so the UI
 *    stays responsive instead of crashing.
 */
using CommodityPredictorUI.Models;
using System.IO;
using System.Net.Http;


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
            Timeout = Timeout.InfiniteTimeSpan  // rely on per call CancellationToken/external timeouts
        };

        public BackendClient() { }

        /// <summary>
        /// Upload the given file paths (existing files only) as multipart/form-data to /upload.
        /// Optionally appends ?dedup=true to let the backend deduplicate on the server side.
        /// </summary>
        public async Task UploadAsync(IEnumerable<string> filePaths, bool dedup = true, CancellationToken ct = default)
        {
            if (filePaths is null) throw new ArgumentNullException(nameof(filePaths));

            using var form = new MultipartFormDataContent();

            // Only include files that actually exist - each is streamed from local storage
            foreach (var path in filePaths.Where(File.Exists))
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
        /// If the payload cannot be parsed, returns an empty dto instead of throwing.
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
            catch
            {
                // Corrupt or unexpected payload - return empty instead of crashing the UI
                return new PredictionDto(Array.Empty<History>(), Array.Empty<Forecast>());
            }
        }

        /// <summary>
        /// Executes the provided HTTP operation, ensuring a successful status code and mapping
        /// common network/timeouts to more descriptive exceptions for the UI layer.
        /// </summary>
        private static async Task<HttpResponseMessage> SendAsync(Func<Task<HttpResponseMessage>> op)
        {
            try
            {
                var response = await op().ConfigureAwait(false);
                response.EnsureSuccessStatusCode(); // throws on 400s/500s exceptions
                return response;
            }
            catch (TaskCanceledException ex) when (!ex.CancellationToken.IsCancellationRequested)
            {
                // Distinguish genuine client side timeouts from caller requested cancellations
                throw new TimeoutException("The request to the backend timed out.", ex);
            }
            catch (HttpRequestException ex)
            {
                // Surface a clearer message for connectivity/DNS/refused connection issues
                throw new InvalidOperationException("Cannot reach the backend. Is it running?", ex);
            }
        }
    }
}
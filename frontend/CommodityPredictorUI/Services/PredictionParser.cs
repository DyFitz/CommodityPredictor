/*
 * Converts the backend's JSON payload into lightweight, chart ready DTOs.
 *
 *  - Accepts a JSON string that contain arrays named "series", "history", "trajectory", and "forecast".
 *  - Extracts:
 *      - History points: items with { date, spot_price }.
 *      - Forecast points: items with { date, median, [lower], [upper] } strictly after the last history date.
 *  - De-duplicates entries by date.
 *  - Merges partial forecast bounds across duplicates (keeps any newly provided lower/upper).
 *  - Returns a PredictionDto with ascending date lists for history and forecast.
 *
 *  - Works whether the root is an array or an object containing known arrays.
 *  - Parsing is defensive as an empty/invalid input yield an empty DTO rather than throwing an exception.
 *  - Dates are parsed with DateTime.TryParse (ISO).
 *  - Number reads use a SafeGetDouble helper to avoid exceptions on malformed values.
 */
using System.Text.Json;
using CommodityPredictorUI.Models;

namespace CommodityPredictorUI.Services
{
    /// <summary>
    /// Normalises backend JSON (arrays like history/trajectory/forecast) into lightweight DTOs for charting.
    /// - History: items with { date, spot_price }
    /// - Forecast: items with { date, median, [lower], [upper] } that are strictly after the last history date
    /// De-duplicates by date and merges partial forecast bounds.
    /// </summary>
    public static class PredictionParser
    {
        /// <summary>
        /// Parse a backend JSON payload into a <see cref = "PredictionDto"/>.
        /// Returns an empty DTO on blank input.
        /// </summary>
        public static PredictionDto Parse(string rawJson)
        {
            // Fast path for blank or whitespace only input
            if (string.IsNullOrWhiteSpace(rawJson))
                return new PredictionDto(Array.Empty<History>(), Array.Empty<Forecast>());

            try
            {

                using var doc = JsonDocument.Parse(rawJson);
                var root = doc.RootElement;

                // Candidate items can come either from:
                //  - a root array
                //  - object properties known to hold arrays (series/history/trajectory/forecast)
                var candidateElements = root.ValueKind == JsonValueKind.Array
                                      ? root.EnumerateArray().ToList()
                                      : EnumerateCandidates(root, "series", "history", "trajectory", "forecast").ToList();

                // History dedup by date
                var historyMap = new Dictionary<DateTime, double>();
                DateTime? lastHistory = null;

                foreach (var element in candidateElements)
                {
                    if (!TryGetDate(element, out var dateTime)) continue;

                    // Look for spot_price numbers. Ignore non numeric values safely
                    if (element.TryGetProperty("spot_price", out var spotPriceElement) && spotPriceElement.ValueKind == JsonValueKind.Number)
                    {
                        var spotPriceValue = SafeGetDouble(spotPriceElement);
                        if (spotPriceValue is double spotPrice)
                        {
                            // Deduplicate by date - later entries overwrite earlier ones
                            historyMap[dateTime] = spotPrice;

                            // Track the most recent history date to filter forecast later
                            if (lastHistory is null || dateTime > lastHistory.Value) lastHistory = dateTime;
                        }
                    }
                }

                // Forecast
                var forecastMap = new Dictionary<DateTime, (double? lower, double median, double? upper)>();

                foreach (var element in candidateElements)
                {
                    if (!TryGetDate(element, out var dateTime)) continue;

                    // Require a numeric median - otherwise skip this item
                    if (!element.TryGetProperty("median", out var medianElement) || medianElement.ValueKind != JsonValueKind.Number)
                        continue;

                    // Keep only points strictly after the last observed history date
                    if (lastHistory.HasValue && dateTime <= lastHistory.Value)
                        continue;

                    var median = SafeGetDouble(medianElement) ?? double.NaN;
                    if (double.IsNaN(median)) continue;

                    // Bounds are optional
                    double? lower = null, upper = null;
                    if (element.TryGetProperty("lower", out var lowerElement) && lowerElement.ValueKind == JsonValueKind.Number)
                        lower = SafeGetDouble(lowerElement);
                    if (element.TryGetProperty("upper", out var upperElement) && upperElement.ValueKind == JsonValueKind.Number)
                        upper = SafeGetDouble(upperElement);

                    if (forecastMap.TryGetValue(dateTime, out var existing))
                    {
                        // Merge - preserve existing bounds if new ones are missing or latest median if it exists
                        forecastMap[dateTime] = (lower ?? existing.lower, median, upper ?? existing.upper);
                    }
                    else
                    {
                        forecastMap[dateTime] = (lower, median, upper);
                    }
                }

                // Materialise sorted, deduplicated lists
                var history = historyMap
                            .OrderBy(entry => entry.Key)
                            .Select(entry => new History(entry.Key, entry.Value))
                            .ToList();

                var forecast = forecastMap
                            .OrderBy(entry => entry.Key)
                            .Select(entry => new Forecast(entry.Key, entry.Value.lower, entry.Value.median, entry.Value.upper))
                            .ToList();

                return new PredictionDto(history, forecast);
            }
            catch (JsonException)
            {
                // Malformed JSON -return empty DTO instead of throwing an error
                return new PredictionDto(Array.Empty<History>(), Array.Empty<Forecast>());
            }
            catch
            {
                // Any other unexpected parsing/formatting error will also return empty
                return new PredictionDto(Array.Empty<History>(), Array.Empty<Forecast>());
            }
        }

        /// <summary>
        /// If the root is an object, iterate any array valued properties that match the given keys.
        /// </summary>
        private static IEnumerable<JsonElement> EnumerateCandidates(JsonElement root, params string[] keys)
        {
            foreach (var key in keys)
            {
                if (root.TryGetProperty(key, out var element) && element.ValueKind == JsonValueKind.Array)
                {
                    foreach (var item in element.EnumerateArray())
                        yield return item;
                }
            }
        }

        /// <summary>
        /// Try to read a usable DateTime from element.date
        /// Accepts non ISO values if TryParse succeeds.
        /// </summary>
        private static bool TryGetDate(JsonElement element, out DateTime dateTime)
        {
            dateTime = default;
            if (!element.TryGetProperty("date", out var dateElement)) return false;
            var dateString = dateElement.GetString();
            if (string.IsNullOrWhiteSpace(dateString)) return false;
            return DateTime.TryParse(dateString, out dateTime);
        }

        /// <summary>
        /// Defensive number reader that returns null instead of throwing on malformed numbers.
        /// </summary>
        private static double? SafeGetDouble(JsonElement element)
        {
            try { return element.GetDouble(); }
            catch { return null; }
        }
    }
}
/*
 * Normalises the backend json response that contains array series like history, trajectory and forecast
 * into lightweight DTOs for charting.
 */
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace CommodityPredictorUI.Serialization
{
    // Simple DTOs to represent what is needed for charting
    public sealed class HistoryPoint
    {
        public DateTime Date { get; }
        public double SpotPrice { get; }
        public HistoryPoint(DateTime date, double spotPrice)
        {
            Date = date;
            SpotPrice = spotPrice;
        }
    }

    public sealed class ForecastPoint
    {
        public DateTime Date { get; }
        public double? Lower { get; }
        public double Median { get; }
        public double? Upper { get; }
        public ForecastPoint(DateTime date, double? lower, double median, double? upper)
        {
            Date = date;
            Lower = lower;
            Median = median;
            Upper = upper;
        }
    }

    public sealed class PredictionDto
    {
        public IReadOnlyList<HistoryPoint> History { get; }
        public IReadOnlyList<ForecastPoint> Forecast { get; }
        public PredictionDto(IReadOnlyList<HistoryPoint> history, IReadOnlyList<ForecastPoint> forecast)
        {
            History = history;
            Forecast = forecast;
        }
    }

    public static class PredictionParser
    {
        /// Parse raw backend json into a minimal DTO the chart builder can use
        /// History points come from elements containing {date, spot_price}
        /// Forecast points come from elements containing {date, median, [lower], [upper]} after the last history date
        public static PredictionDto Parse(string rawJson)
        {
            if (string.IsNullOrWhiteSpace(rawJson))
                return new PredictionDto(Array.Empty<HistoryPoint>(), Array.Empty<ForecastPoint>());

            using var doc = JsonDocument.Parse(rawJson);
            var root = doc.RootElement;

            // Materialise all candidate items once so we can iterate multiple times
            var all = root.ValueKind == JsonValueKind.Array
                ? root.EnumerateArray().ToList()
                : EnumerateCandidates(root, "series", "history", "trajectory", "forecast").ToList();

            // 1) History (date + spot_price)
            var history = new List<HistoryPoint>();
            DateTime? lastHist = null;

            foreach (var it in all)
            {
                if (!TryGetDate(it, out var dt)) continue;

                if (it.TryGetProperty("spot_price", out var spEl) && spEl.ValueKind == JsonValueKind.Number)
                {
                    var sp = SafeGetDouble(spEl);
                    if (sp is double v)
                    {
                        history.Add(new HistoryPoint(dt, v));
                        if (lastHist is null || dt > lastHist.Value) lastHist = dt;
                    }
                }
            }

            // 2) Forecast (date + median [+lower, +upper]) — future only relative to lastHist
            var forecast = new List<ForecastPoint>();
            foreach (var it in all)
            {
                if (!TryGetDate(it, out var dt)) continue;

                if (!it.TryGetProperty("median", out var medEl) || medEl.ValueKind != JsonValueKind.Number)
                    continue;

                if (lastHist.HasValue && dt <= lastHist.Value)
                    continue; // future-only

                var median = SafeGetDouble(medEl) ?? double.NaN;
                if (double.IsNaN(median)) continue;

                double? lower = null, upper = null;
                if (it.TryGetProperty("lower", out var loEl) && loEl.ValueKind == JsonValueKind.Number)
                    lower = SafeGetDouble(loEl);
                if (it.TryGetProperty("upper", out var upEl) && upEl.ValueKind == JsonValueKind.Number)
                    upper = SafeGetDouble(upEl);

                forecast.Add(new ForecastPoint(dt, lower, median, upper));
            }

            // Ensure chronological order
            history = history.OrderBy(h => h.Date).ToList();
            forecast = forecast.OrderBy(f => f.Date).ToList();

            return new PredictionDto(history, forecast);
        }

        // Iterate arrays if the root is an object with well known array properties
        private static IEnumerable<JsonElement> EnumerateCandidates(JsonElement root, params string[] keys)
        {
            foreach (var k in keys)
            {
                if (root.TryGetProperty(k, out var el) && el.ValueKind == JsonValueKind.Array)
                {
                    foreach (var item in el.EnumerateArray())
                        yield return item;
                }
            }
        }

        // Try to read a usable DateTime from element.date (string). Non ISO values are allowed
        // as long as DateTime.TryParse can parse them
        private static bool TryGetDate(JsonElement el, out DateTime dt)
        {
            dt = default;
            if (!el.TryGetProperty("date", out var dEl)) return false;
            var ds = dEl.GetString();
            if (string.IsNullOrWhiteSpace(ds)) return false;
            return DateTime.TryParse(ds, out dt);
        }

        // Defensive number reader
        private static double? SafeGetDouble(JsonElement el)
        {
            try { return el.GetDouble(); }
            catch { return null; }
        }
    }
}
/*
 * Takes a parsed PredictionDto and populates the OxyPlot series used by the UI.
 * 
 *  - Clears the provided series so the chart can be reused across multiple predictions;
 *  - Adds observed (history) points to a LineSeries;
 *  - Adds forecast "median" points to a LineSeries;
 *  - Adds an uncertainty band using an AreaSeries when both lower/upper bounds exist;
 *  - Fits the DateTime X-axis to the visible data range and invalidates the plot to refresh.
 *
 *  - dto.History and dto.Forecast are already sorted ascending by date and forecast points
 *    are strictly after the last history point (as prepared by PredictionParser.Parse).
 *  - The caller creates the PlotModel and series (via ChartFactory) and holds references
 *    to reuse them across updates.
 */
using OxyPlot;
using OxyPlot.Axes;
using OxyPlot.Series;
using CommodityPredictorUI.Models;

namespace CommodityPredictorUI.Charting
{
    internal static class ChartBuilder
    {
        /// <summary>
        /// Clears and repopulates the provided OxyPlot series from a <see cref="PredictionDto"/>,
        /// then adjusts the DateTime X-axis to fit the data and refreshes the chart.
        /// </summary>
        /// <param name = "chart"> The target <see cref = "PlotModel"/> to invalidate once updated. </param>
        /// <param name = "observed"> Line series for historical spot prices. </param>
        /// <param name= "median" > Line series for median forecast values. </param>
        /// <param name = "intervalBand">
        /// Area series for the forecast interval; uses Points (upper) and Points2 (lower).
        /// Only drawn when both bounds are present for a date.
        /// </param>
        /// <param name = "dto"> Lightweight DTO containing sorted history and forecast points. </param>
        internal static void RefreshChart(PlotModel chart, LineSeries observed, LineSeries median,
                                          AreaSeries intervalBand, PredictionDto dto)
        {
            // Defensive null checks
            if (chart is null || observed is null || median is null || intervalBand is null || dto is null)
                return;

            // Start from a clean slate so the chart instance is safe to reuse between requests
            observed.Points.Clear();
            median.Points.Clear();
            intervalBand.Points.Clear();
            intervalBand.Points2.Clear();

            // The DateTimeAxis stores dates as doubles - convert each DateTime to axis coordinates
            foreach (var history in dto.History)
            {
                var axis = DateTimeAxis.ToDouble(history.Date);
                observed.Points.Add(new DataPoint(axis, history.SpotPrice));
            }

            // Only add a band point when both lower and upper exist; otherwise the band will
            // have natural gaps (which is preferable to drawing misleading intervals)
            foreach (var forecast in dto.Forecast)
            {
                var axis = DateTimeAxis.ToDouble(forecast.Date);
                median.Points.Add(new DataPoint(axis, forecast.Median));

                if (forecast.Lower.HasValue && forecast.Upper.HasValue)
                {
                    // AreaSeries expects the top edge in Points and the bottom edge in Points2
                    intervalBand.Points.Add(new DataPoint(axis, forecast.Upper.Value));
                    intervalBand.Points2.Add(new DataPoint(axis, forecast.Lower.Value));
                }
            }

            // Derive min/max from the first/last items of each already sorted line
            var dateAxis = chart.Axes.OfType<DateTimeAxis>().FirstOrDefault();
            if (dateAxis != null)
            {
                double minAxis = double.PositiveInfinity, maxAxis = double.NegativeInfinity;

                if (observed.Points.Count > 0)
                {
                    minAxis = Math.Min(minAxis, observed.Points[0].X);
                    maxAxis = Math.Max(maxAxis, observed.Points[^1].X);
                }
                if (median.Points.Count > 0)
                {
                    minAxis = Math.Min(minAxis, median.Points[0].X);
                    maxAxis = Math.Max(maxAxis, median.Points[^1].X);
                }

                // Only apply if data is found
                if (!double.IsInfinity(minAxis) && !double.IsInfinity(maxAxis))
                {
                    dateAxis.Minimum = minAxis;
                    dateAxis.Maximum = maxAxis;
                }
            }

            // Trigger a redraw - true means update data bindings
            chart.InvalidatePlot(true);
        }
    }
}
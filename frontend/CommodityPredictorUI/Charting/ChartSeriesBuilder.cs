/*
 * Given a parsed predition dto, clear and repopulate the Oxyplot series used by the frontend.
 * Fixes date on the x axis each time.
 * 
 * It assumes dto.History and dto.Forecast are already sorted in PredictionParser.
 */
using OxyPlot;
using OxyPlot.Axes;
using OxyPlot.Series;
using CommodityPredictorUI.Serialization;

namespace CommodityPredictorUI.Charting
{
    internal static class ChartSeriesBuilder
    {
        internal static void RefreshChart(
            PlotModel chart,
            LineSeries observed,
            LineSeries median,
            AreaSeries intervalBand,
            PredictionDto dto)
        {
            if (chart is null || observed is null || median is null || intervalBand is null || dto is null)
                return;

            // Clear chart for reuse
            observed.Points.Clear();
            median.Points.Clear();
            intervalBand.Points.Clear();
            intervalBand.Points2.Clear();

            // Fill observed
            foreach (var h in dto.History)
            {
                var x = DateTimeAxis.ToDouble(h.Date);
                observed.Points.Add(new DataPoint(x, h.SpotPrice));
            }

            // Fill forecast + uncertainty band (when both bounds present)
            foreach (var f in dto.Forecast)
            {
                var x = DateTimeAxis.ToDouble(f.Date);
                median.Points.Add(new DataPoint(x, f.Median));

                if (f.Lower.HasValue && f.Upper.HasValue)
                {
                    intervalBand.Points.Add(new DataPoint(x, f.Upper.Value));
                    intervalBand.Points2.Add(new DataPoint(x, f.Lower.Value));
                }
            }

            // Fit X axis to data in observed/median
            var dateAxis = chart.Axes.OfType<DateTimeAxis>().FirstOrDefault();
            if (dateAxis != null)
            {
                double minX = double.PositiveInfinity, maxX = double.NegativeInfinity;

                if (observed.Points.Count > 0)
                {
                    minX = Math.Min(minX, observed.Points[0].X);
                    maxX = Math.Max(maxX, observed.Points[^1].X);
                }
                if (median.Points.Count > 0)
                {
                    minX = Math.Min(minX, median.Points[0].X);
                    maxX = Math.Max(maxX, median.Points[^1].X);
                }

                if (!double.IsInfinity(minX) && !double.IsInfinity(maxX))
                {
                    dateAxis.Minimum = minX;
                    dateAxis.Maximum = maxX;
                }
            }

            chart.InvalidatePlot(true);
        }
    }
}
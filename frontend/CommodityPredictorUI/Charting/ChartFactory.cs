/*
 * Centralises creation of the OxyPlot PlotModel used by the Analysis screen, including:
 * 
 *  - A DateTime X-axis and a linear Y-axis with gridlines
 *  - A legend positioned top right
 *  - Three preconfigured series returned to the caller:
 *      observed -> LineSeries for historical spot prices
 *      median -> LineSeries for forecast medians
 *      intervalBand -> AreaSeries for the forecast interval (e.g., 5 to 95%)
 */
using OxyPlot;
using OxyPlot.Axes;
using OxyPlot.Legends;
using OxyPlot.Series;

namespace CommodityPredictorUI.Charting
{
    /// <summary>
    /// Factory for the standard analysis chart. Keeps all OxyPlot setup in one place and
    /// returns the model plus the pre-attached series instances for later updates.
    /// </summary>
    internal static class ChartFactory
    {
        /// <summary>
        /// Creates a ready to use <see cref = "PlotModel"/> with axes, legend, and three series:
        /// observed history (line), forecast median (line), and forecast interval (area).
        /// The created series are also returned via "out" parameters for reuse.
        /// </summary>
        /// <param name = "observed"> Line series for historical spot prices. </param>
        /// <param name = "median"> Line series for forecast medians. </param>
        /// <param name = "intervalBand"> Area series representing the forecast interval (upper/lower). </param>
        /// <returns> A configured <see cref = "PlotModel"/> with the series already added. </returns>
        internal static PlotModel CreateDefaultModel(out LineSeries observed, out LineSeries median, out AreaSeries intervalBand)
        {
            var model = new PlotModel { Title = "Commodity Price Forecast" };

            // X-axis: DateTime at the bottom
            model.Axes.Add(new DateTimeAxis
            {
                Position = AxisPosition.Bottom,
                Title = "Date",
                StringFormat = "yyyy-MM-dd",            // Match the ISO date format used everywhere in the UI
                MajorGridlineStyle = LineStyle.Solid,
                MinorGridlineStyle = LineStyle.Dot,

                // Placeholder range - prevents an empty axis before the first refresh
                // ChartBuilder will later clamp this to the true min/max of the data
                Minimum = DateTimeAxis.ToDouble(new DateTime(2000, 1, 1)),
                Maximum = DateTimeAxis.ToDouble(new DateTime(2004, 1, 1))
            });

            // Y-axis: Linear on the left (prices)
            model.Axes.Add(new LinearAxis
            {
                Position = AxisPosition.Left,
                Title = "Price",
                MajorGridlineStyle = LineStyle.Solid,
                MinorGridlineStyle = LineStyle.Dot
            });

            // Legend in the top right corner
            model.Legends.Add(new Legend { LegendPosition = LegendPosition.RightTop });

            // These are created here and returned so the caller can hold references and update points efficiently
            observed = new LineSeries { Title = "Observed", StrokeThickness = 2 };
            median = new LineSeries { Title = "Forecast", StrokeThickness = 2 };

            // AreaSeries draws the region between Points (upper) and Points2 (lower)
            intervalBand = new AreaSeries
            {
                Title = "5 – 95% Confidence Interval",
                StrokeThickness = 1,
                Fill = OxyColor.FromArgb(60, OxyColors.SkyBlue.R, OxyColors.SkyBlue.G, OxyColors.SkyBlue.B)
            };

            // Attach in this order so the band renders behind the lines
            model.Series.Add(intervalBand);
            model.Series.Add(observed);
            model.Series.Add(median);

            // Prepare for first render - false since no points are set yet
            model.InvalidatePlot(false);
            return model;
        }
    }
}
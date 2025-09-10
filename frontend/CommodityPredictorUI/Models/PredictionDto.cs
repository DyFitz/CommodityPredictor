/*
 * Immutable container passed from parsing/network layer to the charting layer.
 *
 *  - History: Read only list of observed points used for the "Observed" line.
 *  - Forecast: Read only list of forecast points used for the median line and interval band.
 *
 *  - Lists are typically sorted by Date ascending before constructing the DTO,
 *    so ChartBuilder can compute axis ranges efficiently.
 */
namespace CommodityPredictorUI.Models
{
    /// <summary>
    /// Data transfer object bundling history and forecast series for chart rendering.
    /// </summary>
    public sealed class PredictionDto
    {
        /// <summary>
        /// Historical observations (read only list), sorted by ascending date.
        /// </summary>
        public IReadOnlyList<History> History { get; }


        /// <summary>
        /// Forecast points (read only list), sorted by ascending date.
        /// </summary>
        public IReadOnlyList<Forecast> Forecast { get; }

        /// <summary>
        /// Create a DTO that bundles observed history with forecasted values.
        /// </summary>
        /// <param name = "history"> Read only list of observed points. </param>
        /// <param name = "forecast"> Read only list of forecast points. </param>
        public PredictionDto(IReadOnlyList<History> history, IReadOnlyList<Forecast> forecast)
        {
            History = history;
            Forecast = forecast;
        }
    }
}
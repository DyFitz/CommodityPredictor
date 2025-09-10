/*
 * Immutable value object representing one observed (historical) data point.
 *
 *  - Date: Observation date on the X-axis.
 *  - SpotPrice: Observed price/value used to draw the historical line.
 *
 *  - Collected in PredictionDto.History and rendered by ChartBuilder as the "Observed" LineSeries.
 */
namespace CommodityPredictorUI.Models
{
    /// <summary>
    /// One historical observation (date + observed spot price).
    /// </summary>
    public sealed class History
    {
        /// <summary>
        /// Observation date represented on the chart's DateTime axis.
        /// </summary>
        public DateTime Date { get; }

        /// <summary>
        /// Observed (historical) spot price for the given date.
        /// </summary>
        public double SpotPrice { get; }

        /// <summary>
        /// Create a historical observation.
        /// </summary>
        /// <param name = "date"> Date of the observation. </param>
        /// <param name = "spotPrice"> Observed price/value on that date. </param>
        public History(DateTime date, double spotPrice)
        {
            Date = date;
            SpotPrice = spotPrice;
        }
    }
}
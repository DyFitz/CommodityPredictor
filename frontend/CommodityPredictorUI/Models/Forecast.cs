/*
 * Immutable value object representing one forecasted data point.
 *
 *  - Date: The forecast date on the X-axis.
 *  - Lower: Optional lower bound (e.g., 5th percentile); null if unavailable.
 *  - Median: The central/median forecast value (always present).
 *  - Upper: Optional upper bound (e.g., 95th percentile); null if unavailable.
 *
 *  - Parsed into a PredictionDto and rendered by ChartBuilder:
 *      - Median -> plotted as a LineSeries.
 *      - Lower/Upper -> used to draw the confidence band (AreaSeries) when both exist.
 */
namespace CommodityPredictorUI.Models
{
    /// <summary>
    /// One forecasted point (median plus optional lower/upper interval) for a given date.
    /// </summary>
    public sealed class Forecast
    {
        /// <summary>
        /// Forecast date represented on the chart's DateTime axis.
        /// </summary>
        public DateTime Date { get; }

        /// <summary>
        /// Optional lower confidence bound for this date (null if not provided).
        /// </summary>
        public double? Lower { get; }

        /// <summary>
        /// Median/central forecast value for this date.
        /// </summary>
        public double Median { get; }

        /// <summary>
        /// Optional upper confidence bound for this date (null if not provided).
        /// </summary>
        public double? Upper { get; }

        /// <summary>
        /// Create a forecast point with median and optional lower/upper bounds.
        /// </summary>
        /// <param name = "date"> Date the forecast applies to. </param>
        /// <param name = "lower"> Lower bound (or null if unavailable). </param>
        /// <param name = "median"> Median forecast value (required). </param>
        /// <param name = "upper"> Upper bound (or null if unavailable). </param>
        public Forecast(DateTime date, double? lower, double median, double? upper)
        {
            Date = date;
            Lower = lower;
            Median = median;
            Upper = upper;
        }
    }
}
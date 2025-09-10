/*
 * Ensure the chart is wired correctly (axes/legend/series order) and that
 * ChartBuilder populates data and frames the X-axis to the visible range.
 *
 *  - Prevents regressions where series get attached in the wrong order (band should be behind lines).
 *  - Catches mistakes where the X-axis doesn’t fit the data or the band is drawn with partial bounds.
 */
using Microsoft.VisualStudio.TestTools.UnitTesting;
using CommodityPredictorUI.Charting;
using CommodityPredictorUI.Models;
using OxyPlot.Axes;
using System;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public class ChartingTests
    {
        [TestMethod]
        public void ChartFactory_BuildsExpectedAxesLegendAndSeriesOrder()
        {
            // Arrange / Act
            var model = ChartFactory.CreateDefaultModel(out var observed, out var median, out var band);

            // Assert
            Assert.IsNotNull(model);

            // Axes present in expected positions
            Assert.IsInstanceOfType(model.Axes[0], typeof(DateTimeAxis));
            Assert.AreEqual(AxisPosition.Bottom, model.Axes[0].Position, "X axis should be bottom DateTime axis.");
            Assert.AreEqual(AxisPosition.Left, model.Axes[1].Position, "Y axis should be left linear axis.");

            // Series order - band behind lines, then observed, then median
            Assert.AreSame(band, model.Series[0], "Band should render behind the lines.");
            Assert.AreSame(observed, model.Series[1], "Observed line should be above band.");
            Assert.AreSame(median, model.Series[2], "Median line should be above band.");

            // Legend titles visible
            Assert.AreEqual("Observed", observed.Title);
            Assert.AreEqual("Forecast", median.Title);
        }

        [TestMethod]
        public void ChartBuilder_PopulatesSeries_FitsXAxis_AndSkipsHalfIntervals()
        {
            // Arrange
            var model = ChartFactory.CreateDefaultModel(out var observed, out var median, out var band);
            var dto = new PredictionDto(
                history: new[]
                {
                    new History(new DateTime(2025,1,1), 100),
                    new History(new DateTime(2025,1,2), 105)
                },

                forecast: new[]
                {
                    // Both bounds -> contributes to band
                    new Forecast(new DateTime(2025,1,3), lower: 95, median: 110, upper: 125),
                    // Only upper bound -> should be skipped for the band (no misleading half intervals)
                    new Forecast(new DateTime(2025,1,4), lower: null, median: 120, upper: 140)
                });

            // Act
            ChartBuilder.RefreshChart(model, observed, median, band, dto);

            // Assert - points added
            Assert.AreEqual(2, observed.Points.Count);
            Assert.AreEqual(2, median.Points.Count);
            Assert.AreEqual(1, band.Points.Count, "Band (upper) should include only dates with both bounds.");
            Assert.AreEqual(1, band.Points2.Count, "Band (lower) should include only dates with both bounds.");

            // Assert - X-axis range spans from first history to last forecast
            var xMin = DateTimeAxis.ToDouble(new DateTime(2025, 1, 1));
            var xMax = DateTimeAxis.ToDouble(new DateTime(2025, 1, 4));
            var axis = (DateTimeAxis)model.Axes[0];
            Assert.IsTrue(axis.Minimum <= xMin && axis.Maximum >= xMax, "Axis should fit all data.");
        }
    }
}

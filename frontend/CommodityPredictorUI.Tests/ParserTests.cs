/*
 * High signal tests for the JSON -> DTO pipeline in PredictionParser.
 *
 *  - The UI depends on clean, predictable DTOs and should not crash on bad inputs.
 *  - Enforce domain rules here: "forecast points must be strictly after last history date"
 *    and "duplicates are merged with last write and bounds merged".
 */
using Microsoft.VisualStudio.TestTools.UnitTesting;
using CommodityPredictorUI.Services;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public class ParserTests
    {
        [TestMethod]
        public void Parse_BlankOrInvalid_ReturnsEmptyDto()
        {
            // Arrange
            var blank = "";
            var invalid = "{ not json ";

            // Act
            var blankDto = PredictionParser.Parse(blank);
            var invalidDto = PredictionParser.Parse(invalid);

            // Assert
            Assert.AreEqual(0, blankDto.History.Count, "Blank input should not produce history points.");
            Assert.AreEqual(0, blankDto.Forecast.Count, "Blank input should not produce forecast points.");
            Assert.AreEqual(0, invalidDto.History.Count, "Invalid JSON should yield empty history.");
            Assert.AreEqual(0, invalidDto.Forecast.Count, "Invalid JSON should yield empty forecast.");
        }

        [TestMethod]
        public void Parse_DedupsHistory_FiltersForecastAfterLastHistory_AndMergesBounds()
        {
            // Arrange - dup history date, forecast on last history date (should be filtered),
            // two entries for same forecast date (median latest and bounds merged)
            var json = """
            {
              "history": [{"date":"2025-09-01","spot_price":100},
                          {"date":"2025-09-02","spot_price":101},
                          {"date":"2025-09-02","spot_price":102}
              ],

              "forecast": [{"date":"2025-09-02","median":200},
                           {"date":"2025-09-03","median":210,"lower":190},
                           {"date":"2025-09-03","median":211,"upper":230}
              ]
            }
            """;

            // Act
            var dto = PredictionParser.Parse(json);

            // Assert - history dedup, forecast after 2025-09-02, bounds merged
            Assert.AreEqual(2, dto.History.Count, "Should deduplicate history by date.");
            Assert.AreEqual(102, dto.History[1].SpotPrice, "Latest value for duplicate date should show.");

            Assert.AreEqual(1, dto.Forecast.Count, "Forecast must be after last history date.");
            Assert.AreEqual(211, dto.Forecast[0].Median, "Last median for same date should show.");
            Assert.AreEqual(190, dto.Forecast[0].Lower, "Lower bound should merge across duplicates.");
            Assert.AreEqual(230, dto.Forecast[0].Upper, "Upper bound should merge across duplicates.");
        }
    }
}
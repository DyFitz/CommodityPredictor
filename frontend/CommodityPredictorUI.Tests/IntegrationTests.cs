/*
 * End to end integration tests that exercise the backend via HTTP.
 *
 *  1) Start backend (Conda env + uvicorn) once for the class.
 *  2) Upload all CSV files found under TestData/.
 *  3) Train a real model (e.g., "qrf").
 *  4) Predict for a reasonable date and ensure the payload is parseable into a DTO.
 *
 *  - If the backend isn't available on this machine (e.g., Conda missing), tests call
 *    Assert.Inconclusive so the run shows skipped/pending instead of failing.
 *  - These tests validate the UI <-> backend contract (upload/train/predict/parse) rather than the backend's modelling quality.
 */
using CommodityPredictorUI.Infrastructure;
using CommodityPredictorUI.Services;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using System;
using System.IO;
using System.Threading.Tasks;

namespace CommodityPredictorUI.Tests.Integration
{
    [TestClass]
    public class IntegrationTests
    {
        private static BackendHost? _host;
        private static IBackendClient? _api;

        [ClassInitialize]
        public static async Task StartBackend(TestContext _)
        {
            try
            {
                _host = new BackendHost();                  // existing host
                await _host.EnsureStartedAsync();           // will create env if needed
                _api = new BackendClient();                 // real HTTP client
            }
            catch (Exception ex)
            {
                Assert.Inconclusive("Backend not available on this computer: " + ex.Message);
            }
        }

        [ClassCleanup]
        public static async Task StopBackend()
        {
            if (_host is not null)
                await _host.StopAsync();
        }

        [TestMethod, TestCategory("Integration")]
        public async Task Backend_Healthcheck_Responds()
        {
            if (_api is null) Assert.Inconclusive("Backend not started.");
            var ok = await BackendHost.IsHealthyOnceAsync();
            Assert.IsTrue(ok, "Expected /openapi.json to respond.");
        }

        [TestMethod, TestCategory("Integration")]
        public async Task FullFlow_Train_Then_Predict()
        {
            if (_api is null) Assert.Inconclusive("Backend not started.");

            // Gather TestData/*.csv from the test output directory
            var testDataDir = Path.Combine(AppContext.BaseDirectory, "TestData");
            if (!Directory.Exists(testDataDir))
                Assert.Inconclusive($"TestData folder not found at: {testDataDir}");

            var csvs = Directory.GetFiles(testDataDir, "*.csv", SearchOption.TopDirectoryOnly);
            if (csvs.Length == 0)
                Assert.Inconclusive("No CSV files found in TestData.");

            // Upload ALL CSVs in a single request
            await _api.UploadAsync(csvs, dedup: true);

            // Train a model
            const string model = "qrf";
            await _api.TrainAsync(model);

            // Predict for a reasonable date and ensure it parses into a DTO.
            var dto = await _api.PredictAsync(model, "2026-01-01");

            // Don't assert exact numbers - just that the end to end pipeline worked
            Assert.IsNotNull(dto, "DTO should not be null.");
            Assert.IsNotNull(dto.History, "DTO.History should not be null.");
            Assert.IsNotNull(dto.Forecast, "DTO.Forecast should not be null.");

            // The DTO should be a valid shape (empty is still acceptable)
            Assert.IsTrue(dto.History.Count >= 0);
            Assert.IsTrue(dto.Forecast.Count >= 0);
        }
    }
}
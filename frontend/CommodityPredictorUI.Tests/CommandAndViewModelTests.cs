/*
 * Verify user facing command behaviour and the AnalysisViewModel’s enablement + Busy/Status transitions.
 *
 *  - Tests use reflection (not code changes) to set IsBackendReady and invoke DoPredictAsync().
 *  - A simple FakeBackendClient simulates backend results or failures.
 */
using CommodityPredictorUI.Framework;
using CommodityPredictorUI.Models;
using CommodityPredictorUI.ViewModels;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Input;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public class CommandAndViewModelTests
    {
        [TestMethod]
        public async Task RelayCommand_DisablesWhileExecuting_ThenReenables()
        {
            // Arrange - a command that completes when signalled
            var gate = new TaskCompletionSource();
            var cmd = new RelayCommand(async _ => await gate.Task);

            // Act - start
            Assert.IsTrue(cmd.CanExecute(null), "Should be enabled before execution.");
            cmd.Execute(null);
            await Task.Delay(10); // allow _isExecuting to be set

            // Assert - disabled while running
            Assert.IsFalse(cmd.CanExecute(null), "Should disable while the delegate is running.");

            // Finish and allow finally to run
            gate.SetResult();
            await Task.Delay(10);

            Assert.IsTrue(cmd.CanExecute(null), "Should re-enable after completion.");
        }

        [TestMethod]
        public void AnalysisVM_Predict_Enablement_FollowsInputs_AndBackendReady()
        {
            // Arrange
            var vm = new AnalysisViewModel(new FakeBackendClient());
            ForceBackendReady(vm);

            vm.ModelName = "qrf";
            vm.PredictionDate = "2025-09-01";

            var predict = (ICommand)typeof(AnalysisViewModel).GetProperty("PredictCommand")!.GetValue(vm)!;

            // Assert - enabled when ready + inputs valid
            Assert.IsTrue(predict.CanExecute(null), "Predict should enable when backend is ready and inputs are valid.");

            // Invalidate with a bad date - should disable
            vm.PredictionDate = "not-a-date";
            Assert.IsFalse(predict.CanExecute(null), "Predict should disable for invalid date.");
        }

        [TestMethod]
        public async Task AnalysisVM_Predict_UpdatesStatusAndBusy_OnSuccessAndFailure()
        {
            // Arrange - mock backend
            var fake = new FakeBackendClient();
            var vm = new AnalysisViewModel(fake);
            ForceBackendReady(vm);

            vm.ModelName = "qrf";
            vm.PredictionDate = "2025-09-01";

            // Success path
            fake.NextPrediction = new PredictionDto(new[] { new History(new DateTime(2025, 1, 1), 100) },
                                                    new[] { new Forecast(new DateTime(2025, 1, 2), 95, 110, 125) });

            var predictMethod = typeof(AnalysisViewModel).GetMethod("DoPredictAsync", BindingFlags.NonPublic | BindingFlags.Instance)!;

            // Act
            Assert.IsFalse(vm.IsBusy, "Precondition.");
            await predictMethod.Invoke(vm, Array.Empty<object>())!.AsTask();

            // Assert
            StringAssert.Contains(vm.Status, "Prediction received", "Success should set a positive status.");
            Assert.IsFalse(vm.IsBusy, "Busy should be false after completion.");

            // Failure path
            fake.ThrowOnPredict = new InvalidOperationException("boom");

            await predictMethod.Invoke(vm, Array.Empty<object>())!.AsTask();

            StringAssert.Contains(vm.Status, "Prediction error", "Failure should set an error status.");
            Assert.IsFalse(vm.IsBusy, "Busy should be false even after errors.");
        }

        private static void ForceBackendReady(AnalysisViewModel vm)
        {
            // Flip the property via reflection so commands can enable in tests
            var prop = typeof(AnalysisViewModel).GetProperty("IsBackendReady",
                       BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            prop!.SetValue(vm, true);
        }
    }

    /// <summary>
    /// Minimal fake backend for unit tests - returns scripted results without network or process.
    /// </summary>
    internal sealed class FakeBackendClient : CommodityPredictorUI.Services.IBackendClient
    {
        public PredictionDto? NextPrediction { get; set; }
        public Exception? ThrowOnPredict { get; set; }

        public Task UploadAsync(IEnumerable<string> filePaths, bool dedup = true, CancellationToken ct = default)
            => Task.CompletedTask;

        public Task TrainAsync(string modelName, CancellationToken ct = default)
            => Task.CompletedTask;

        public Task<PredictionDto> PredictAsync(string modelName, string isoDate, CancellationToken ct = default)
        {
            if (ThrowOnPredict is not null) throw ThrowOnPredict;
            return Task.FromResult(NextPrediction ?? new PredictionDto(Array.Empty<History>(), Array.Empty<Forecast>()));
        }
    }

    internal static class ReflectionTaskHelper
    {
        // Helper to allow await a MethodInfo.Invoke result cleanly when it returns Task
        public static async Task AsTask(this object? maybeTask)
        {
            if (maybeTask is Task t) await t;
        }
    }
}
// Lightweight non UI tests for AnalysisVM. These do not hit the backend or touch WPF.
// Asserts three things:
//   1) Default model is "qrf".
//   2) The upload command exists and is enabled by default.
//   3) The predict command is disabled for a bad date and enabled for a valid ISO yyyy-mm-dd date.
//

using Microsoft.VisualStudio.TestTools.UnitTesting;
using CommodityPredictorUI.ViewModels;
using System;
using System.Linq;
using System.Reflection;
using System.Windows.Input;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public class AnalysisVMTests
    {
        [TestMethod]
        public void Defaults_Model_Is_Qrf_And_Upload_Enabled()
        {
            var vm = new AnalysisVM();

            Assert.AreEqual("qrf", vm.SelectedModel, "Default SelectedModel should be 'qrf'.");

            var upload = GetCommand(vm, "UploadCommand");
            Assert.IsNotNull(upload, "Upload command property was not found on AnalysisVM.");
            Assert.IsTrue(upload.CanExecute(null), "Upload should be enabled by default.");
        }

        [TestMethod]
        public void PredictCommand_Disabled_For_Bad_Date_Enabled_For_ISO_Date()
        {
            var vm = new AnalysisVM();

            // Try to set the date via either DateInput or FutureDateInput.
            SetStringProperty(vm, "not-a-date", "DateInput", "FutureDateInput");
            var predict = GetCommand(vm, "PredictCommand");
            Assert.IsNotNull(predict, "Predict command property was not found on AnalysisVM.");

            Assert.IsFalse(predict.CanExecute(null), "Predict should be disabled for an invalid date.");

            SetStringProperty(vm, "2025-09-01", "DateInput", "FutureDateInput");
            Assert.IsTrue(predict.CanExecute(null), "Predict should be enabled for a valid ISO date.");
        }

        private static ICommand GetCommand(object vm, params string[] candidateNames)
        {
            foreach (var name in candidateNames)
            {
                var prop = vm.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public);
                if (prop != null && typeof(ICommand).IsAssignableFrom(prop.PropertyType))
                {
                    var value = prop.GetValue(vm) as ICommand;
                    if (value != null)
                        return value;
                }
            }
            Assert.Fail($"Could not find an ICommand property on {vm.GetType().Name} with any of these names: {string.Join(", ", candidateNames)}");
            return null!; // unreachable because Assert.Fail throws
        }
        private static void SetStringProperty(object vm, string value, params string[] candidateNames)
        {
            foreach (var name in candidateNames)
            {
                var prop = vm.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public);
                if (prop != null && prop.CanWrite && prop.PropertyType == typeof(string))
                {
                    prop.SetValue(vm, value);
                    return;
                }
            }
            Assert.Fail($"Could not set a string property on {vm.GetType().Name}. Tried: {string.Join(", ", candidateNames)}");
        }
    }
}
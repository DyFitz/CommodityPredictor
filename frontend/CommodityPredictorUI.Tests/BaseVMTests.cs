// Tests for BaseVM (the class that implements INotifyPropertyChanged).
// Used to verify two important behaviours:
//   1) SetProperty raises PropertyChanged when the value actually changes;
//   2) SetProperty does not raise PropertyChanged when the new value equals the old value.
// This guards against noisy UI updates and makes bindings predictable.

using Microsoft.VisualStudio.TestTools.UnitTesting;
using CommodityPredictorUI.Base;
using System.ComponentModel;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public class BaseVMTests
    {
        // view model to test BaseVM's SetProperty behaviour
        private sealed class DummyVM : BaseVM
        {
            private string _name = "";
            public string Name
            {
                get => _name;
                set => SetProperty(ref _name, value);
            }
        }

        [TestMethod]
        public void SetProperty_Raises_PropertyChanged_When_Value_Changes()
        {
            var vm = new DummyVM();
            string? lastProperty = null;

            // Listen to change notifications to assert the name is raised
            vm.PropertyChanged += (_, e) => lastProperty = e.PropertyName;

            vm.Name = "Dylan";

            Assert.AreEqual("Name", lastProperty, "PropertyChanged should be raised for 'Name'.");
            Assert.AreEqual("Dylan", vm.Name, "The backing field should be updated.");
        }

        [TestMethod]
        public void SetProperty_Does_Not_Raise_When_Value_Is_Same()
        {
            var vm = new DummyVM { Name = "Dylan" };
            var raisedCount = 0;

            vm.PropertyChanged += (_, __) => raisedCount++;

            vm.Name = "Dylan"; // same value

            Assert.AreEqual(0, raisedCount, "PropertyChanged should not fire when value is unchanged.");
        }
    }
}
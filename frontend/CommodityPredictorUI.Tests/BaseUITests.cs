// Smoke tests for BaseUI (ICommand implementation).
// Checks that:
//   1) CanExecute respects the predicate.
//   2) Execute actually runs the provided action.
//   3) Verifies that BaseUI forwards WPF's global requery.

using System;
using System.Windows.Input;
using System.Windows.Threading;
using CommodityPredictorUI.Base;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CommodityPredictorUI.Tests
{
    [TestClass]
    public sealed class BaseUITests
    {
        [TestMethod]
        public void CanExecute_Respects_Predicate()
        {
            // Only allow execute when parameter is a non empty string
            var cmd = new BaseUI(_ => { }, p => p is string s && s.Length > 0);

            // Act + Assert
            Assert.IsFalse(cmd.CanExecute(null));
            Assert.IsFalse(cmd.CanExecute(""));
            Assert.IsTrue(cmd.CanExecute("ok"));
        }

        [TestMethod]
        public void Execute_Runs_Action()
        {
            // Arrange
            bool ran = false;
            var cmd = new BaseUI(_ => ran = true);

            // Act
            cmd.Execute(null);

            // Assert
            Assert.IsTrue(ran, "Action passed to BaseUI must be executed");
        }

        [TestMethod]
        public void CanExecuteChanged_Propagates_From_CommandManager()
        {
            // Arrange
            var cmd = new BaseUI(_ => { });
            bool raised = false;
            cmd.CanExecuteChanged += (_, __) => raised = true;

            // Act - ask WPF to requery then process the dispatcher queue once
            CommandManager.InvalidateRequerySuggested();

            var frame = new DispatcherFrame();
            Dispatcher.CurrentDispatcher.BeginInvoke(
                DispatcherPriority.Background,
                new Action(() => frame.Continue = false));
            Dispatcher.PushFrame(frame);

            // Assert
            Assert.IsTrue(raised, "RequerySuggested should trigger CanExecuteChanged via BaseUI");
        }
    }
}
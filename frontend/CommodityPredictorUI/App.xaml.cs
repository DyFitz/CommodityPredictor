/*
 * The WPF app entry point - runs setup code when the app starts and catches unexpected
 * errors in one place. It sets ShutdownMode so the process exits when the main window
 * closes, and it hooks global exception handlers such as DispatcherUnhandledException etc.
*/

using System;
using System.Windows;

namespace CommodityPredictorUI
{
    public partial class App : Application
    {
        // Runs once when the application starts
        protected override void OnStartup(StartupEventArgs e)
        {
            base.OnStartup(e);

            // Tell WPF to shut down the entire process when the main window closes.
            // This avoids the app hanging around in memory.
            ShutdownMode = ShutdownMode.OnMainWindowClose;

            // Global catch for UI thread exceptions such as async
            this.DispatcherUnhandledException += App_DispatcherUnhandledException;
        }

        // If something goes wrong in a command (such as a network error) and
        // it was not accounted for explicitly then it still outputs an error to the console.
        private void App_DispatcherUnhandledException(object sender, System.Windows.Threading.DispatcherUnhandledExceptionEventArgs e)
        {
            MessageBox.Show(
                "Unexpected error: " + e.Exception.Message,
                "Error",
                MessageBoxButton.OK,
                MessageBoxImage.Error);

            // Mark as handled so the process does not crash immediately
            e.Handled = true;
        }
    }
}
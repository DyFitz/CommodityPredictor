/*
 * WPF application entry point — centralises startup, shutdown, and global error handling.
 *
 *  - Attaches global exception handlers so unexpected faults show a friendly MessageBox instead of crashing silently.
 *  - Starts the Python backend in the background and exposes a readiness Task (BackendReady) for the UI.
 *  - Ensures the backend is stopped on app exit.
 *
 *  - _backendHost: manages launching and stopping the backend process.
 *  - BackendReady: Task<bool> the rest of the app can await to know if the backend started successfully.
 *  - Backend startup runs on a background Task. Any UI notifications (MessageBox) are sent via Dispatcher.
 */
using System.Windows;
using System.Windows.Threading;

namespace CommodityPredictorUI
{
    public partial class App : Application
    {
        // Host that starts/stops the Python backend process
        private static Infrastructure.BackendHost? _backendHost;

        // A task that completes when the backend has either started successfully (true)
        // or failed to start (false). ViewModels can await this to gate UI actions
        internal static Task<bool> BackendReady { get; private set; } = Task.FromResult(false);

        /// <summary>
        /// Application startup hook. Sets up global exception handlers and kicks off backend startup.
        /// </summary>
        protected override void OnStartup(StartupEventArgs e)
        {
            base.OnStartup(e);

            // Global exception hooks
            this.DispatcherUnhandledException += OnDispatcherUnhandledException;
            AppDomain.CurrentDomain.UnhandledException += OnDomainUnhandledException;
            TaskScheduler.UnobservedTaskException += OnUnobservedTaskException;

            // Start backend. Only a readiness task for the rest of the app to await (no direct process access)
            _backendHost = new Infrastructure.BackendHost();
            BackendReady = Task.Run(async () =>
            {
                try
                {
                    // Ensure the backend process is running and healthy
                    await _backendHost.EnsureStartedAsync().ConfigureAwait(false);
                    return true;
                }
                catch (Exception startError)
                {
                    // Switch to UI thread to show a user friendly error dialog
                    Dispatcher.Invoke(() =>
                    {
                        MessageBox.Show($"Could not start the backend.\n\n{startError.Message}\n\n" +
                                        "If this is a new computer, see \"Getting started\" in README.md, or try:\n" +
                                        "  conda env create -f backend/environment.yml",
                                        "Backend Error",
                                        MessageBoxButton.OK,
                                        MessageBoxImage.Error);
                    });
                    return false;
                }
            });
        }

        /// <summary>
        /// Application exit hook. Stops the backend before the app closes.
        /// Synchronous on purpose: with "async void" the app could exit before the
        /// awaited stop finished, leaving the backend running in the background.
        /// </summary>
        protected override void OnExit(ExitEventArgs e)
        {
            try
            {
                _backendHost?.Stop();
            }
            catch
            {
                // Swallow exceptions during shutdown
            }

            base.OnExit(e);
        }

        /// <summary>
        /// UI thread exceptions: show an error and mark as handled to prevent default crash dialog.
        /// </summary>
        private static void OnDispatcherUnhandledException(object? sender, DispatcherUnhandledExceptionEventArgs args)
        {
            args.Handled = true;
            MessageBox.Show($"Unexpected error:\n\n{args.Exception.Message}", "Error");
        }

        /// <summary>
        /// Non UI fatal exceptions (background threads, etc.). Show best effort message.
        /// </summary>
        private static void OnDomainUnhandledException(object? sender, UnhandledExceptionEventArgs args)
        {
            var ex = args.ExceptionObject as Exception;
            var message = ex?.Message ?? args.ExceptionObject.ToString();
            MessageBox.Show($"Fatal error:\n\n{message}", "Error");
        }

        /// <summary>
        /// Unobserved Task exceptions (e.g., forgotten awaits). Mark observed to avoid escalation and inform the user.
        /// </summary>
        private static void OnUnobservedTaskException(object? sender, UnobservedTaskExceptionEventArgs args)
        {
            args.SetObserved();
            MessageBox.Show($"Background task error:\n\n{args.Exception.Message}", "Error");
        }
    }
}
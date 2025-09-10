/*
 * Async friendly ICommand implementation for MVVM bindings.
 *
 *  - Lets XAML controls (e.g., Button) bind to ViewModel actions.
 *  - Executes an async delegate (Func<object?, Task>) so long operations don't block the UI.
 *  - Prevents re-entrancy while a prior execution is running via _isExecuting.
 *  - Integrates with WPF's CommandManager so the UI auto enables/disables the command.
 *  - Catches exceptions from the delegate and surfaces them with a MessageBox.
 *
 *  - CanExecute returns false during execution to avoid double click races.
 *  - Execute marks as "executing", triggers requery, awaits the async work, then restores state.
 *  - CommandManager.InvalidateRequerySuggested() before/after run nudges WPF to re-check CanExecute.
 */

using System.Windows;
using System.Windows.Input;

namespace CommodityPredictorUI.Framework
{
    public sealed class RelayCommand : ICommand
    {
        private readonly Func<object?, Task> _executeAsync; // Async delegate to run when the command executes
        private readonly Predicate<object?>? _canExecute;   // Optional predicate that controls whether the command is currently enabled
        private bool _isExecuting;                          // True while an execution is in progress - used to gate re-entrancy and CanExecute

        /// <summary>
        /// Create a command that executes an async delegate with an optional can execute predicate.
        /// </summary>
        /// <param name = "executeAsync"> The async work to run when invoked. </param>
        /// <param name = "canExecute">
        /// Optional predicate that returns whether the command may execute (when not already running).
        /// </param>
        /// <exception cref = "ArgumentNullException"> Thrown if executeAsync is null. </exception>
        public RelayCommand(Func<object?, Task> executeAsync, Predicate<object?>? canExecute = null)
        {
            _executeAsync = executeAsync ?? throw new ArgumentNullException(nameof(executeAsync));
            _canExecute = canExecute;
        }

        /// <summary>
        /// Returns whether the command can execute right now.
        /// Disabled while already executing and otherwise governed by the optional predicate.
        /// </summary>
        public bool CanExecute(object? parameter) =>
            !_isExecuting && (_canExecute?.Invoke(parameter) ?? true);

        /// <summary>
        /// Executes the async delegate. While running, the command reports CanExecute = false.
        /// </summary>
        public async void Execute(object? parameter)
        {
            // If UI asked to execute while disabled (or already running) then ignore
            if (!CanExecute(parameter)) return;

            _isExecuting = true;
            CommandManager.InvalidateRequerySuggested();    // Ask WPF to re-check CanExecute on all commands

            try
            {
                await _executeAsync(parameter);             // Run the async work
            }
            catch (Exception ex)
            {
                MessageBox.Show("Action failed:\n\n" + ex.Message, "Error");
            }
            finally
            {
                // Restore state
                _isExecuting = false;
                CommandManager.InvalidateRequerySuggested();
            }
        }


        /// <summary>
        /// Wires into WPF's central command requery mechanism so the framework re-checks CanExecute
        /// automatically on common UI state changes (mouse clicks, text changes, timers, etc.).
        /// </summary>
        public event EventHandler? CanExecuteChanged
        {
            add { CommandManager.RequerySuggested += value; }
            remove { CommandManager.RequerySuggested -= value; }
        }
    }
}
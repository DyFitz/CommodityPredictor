/*
 * Minimal ICommand implementation for MVVM command bindings - allowing buttons to bind
 * to methods in the ViewModels folder.
 *
 * Design:
 *      Wraps an execute Action<object> and an optional can execute Predicate<object> so
 *      additional logic can be plugged in easily.
 *
 * Notes on async:
 *      Passing an async lambda (e.g., async _ => await SaveAsync()), creates an "async void"
 *      in the compiler. Exceptions from that flow end up on the UI dispatcher and are more
 *      manageable. This is suitable for the simple and limited MVVM skeleton being set up.
 */

using System;
using System.Diagnostics;
using System.Windows.Input;

namespace CommodityPredictorUI.Base
{
    // Simple and final: not meant to be inherited
    public sealed class BaseUI : ICommand
    {
        // What to run when the command executes
        private readonly Action<object> _execute;

        // Optional rule that decides if the command is enabled.
        private readonly Predicate<object> _canExecute;

        public BaseUI(Action<object> execute, Predicate<object> canExecute = null)
        {
            _execute = execute ?? throw new ArgumentNullException(nameof(execute));
            _canExecute = canExecute;
        }

        // WPF watches this event to know when to check CanExecute
        // Hooks into the shared CommandManager event so the UI updates itself
        public event EventHandler CanExecuteChanged
        {
            add 
            { 
                CommandManager.RequerySuggested += value!; 
            }
            remove 
            { 
                CommandManager.RequerySuggested -= value!; 
            }
        }

        // If no predicate was clicked, assume the command can run anyway
        public bool CanExecute(object parameter) => _canExecute == null || _canExecute(parameter);

        public void Execute(object parameter)
        {
            try
            {
                _execute(parameter);
            }
            catch (Exception ex)
            {
                // Log for debugging - app level handler shows the message
                Debug.WriteLine("[BaseUI] " + ex);
                throw;
            }
        }

        // Helper so tests and VMs can nudge WPF to reevaluate CanExecute
        public void RaiseCanExecuteChanged() => CommandManager.InvalidateRequerySuggested();
    }
}
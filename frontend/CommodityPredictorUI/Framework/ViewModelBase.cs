/*
 * Minimal base class for MVVM view models that raises change notifications.
 *
 *  - Implements INotifyPropertyChanged so WPF data bindings refresh when properties change.
 *  - Provides two helpers commonly used in property setters:
 *      - NotifyPropertyChanged(name) — explicitly raise the PropertyChanged event.
 *      - SetProperty(ref field, value, name) — assign + notify only when a value actually changed.
 *
 *  - Avoids duplicating boilerplate in every ViewModel and reduces bugs from forgetting to
 *    raise PropertyChanged or raising it unnecessarily.
 *
 * Notes:
 * 
 *  - SetProperty<T> uses EqualityComparer<T>.Default to compare values, which handles both
 *    value types and reference types correctly (including nulls).
 *  - CallerMemberName autofills the property name to prevent passing string literals.
 */
using System.ComponentModel;
using System.Runtime.CompilerServices;

namespace CommodityPredictorUI.Framework
{
    // Abstract as consumed via inheritance by concrete ViewModels - never instantiated directly
    public abstract class ViewModelBase : INotifyPropertyChanged
    {
        // Raised whenever a property value changes so WPF can refresh bound controls
        public event PropertyChangedEventHandler? PropertyChanged;

        /// <summary>
        /// Raise the PropertyChanged event for the given property.
        /// The default value provided by CallerMemberName is the caller’s member name,
        /// which avoids fragile string literals in property setters.
        /// </summary>
        /// <param name = "propertyName"> Name of the property that changed. </param>
        protected void NotifyPropertyChanged([CallerMemberName] string? propertyName = null)
        {
            // Null conditional invoke is the standard, thread safe pattern for events
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }

        /// <summary>
        /// Assigns a backing field and raises PropertyChanged if and only if the value changed.
        /// Use this inside property setters to prevent redundant UI refreshes.
        /// </summary>
        /// <typeparam name = "T"> Type of the property. </typeparam>
        /// <param name = "field"> Reference to the backing field. </param>
        /// <param name = "value"> New value to set. </param>
        /// <param name = "propertyName"> Name of the property.</param>
        /// <returns>
        /// True if the field was updated and a change notification was raised; false if
        /// the new value equals the old value.
        /// </returns>
        protected bool SetProperty<T>(ref T field, T value, [CallerMemberName] string? propertyName = null)
        {
            // Avoid wrongly refreshing the UI when value did not change
            if (EqualityComparer<T>.Default.Equals(field, value))
            {
                return false;
            }

            // Update the field then notify bindings that the property changed
            field = value;
            NotifyPropertyChanged(propertyName);
            return true;
        }
    }
}
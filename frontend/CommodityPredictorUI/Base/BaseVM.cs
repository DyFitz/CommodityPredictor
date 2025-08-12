/*
 * Base class for ViewModels that raises PropertyChanged so that the XAML
 * bindings refresh automatically. Without this, the same boilerplate code
 * would be repeated in every ViewModels file (despite there currently only
 * being one anyway).
*/

using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Windows.Input;

namespace CommodityPredictorUI.Base
{
    // Abstract as it's not instantiated directly
    public abstract class BaseVM : INotifyPropertyChanged
    {
        // Raised whenever a property value changes so WPF can refresh bound controls
        public event PropertyChangedEventHandler PropertyChanged;

        // Helper to raise PropertyChanged
        protected void NotifyPropertyChanged([CallerMemberName] string propertyName = "")
        {
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        }

        // Generic helper to update a backing field and raise PropertyChanged when the value actually changes.
        // Returns true if the field changed; false if the new value equals the old value.
        protected bool SetProperty<T>(ref T field, T value, [CallerMemberName] string propertyName = "")
        {
            // Avoid wrongly refreshing the UI when value did not change
            if (EqualityComparer<T>.Default.Equals(field, value))
            {
                return false;
            }

            field = value;
            NotifyPropertyChanged(propertyName);

            return true;
        }
    }
}
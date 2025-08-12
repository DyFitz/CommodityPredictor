/*
 * The code necessary for the Analysis window. This file wires the view to its
 * view model. For MVVM, it is important to keep UI logic out of the code behind this.
 * Each Window/UserControl needs a file to call InitializeComponent() and assign the
 * DataContext - which is handled here.
 * 
 * Creating the view model directly, e.g., new AnalysisVM(), is for simplicity. Later
 * when dependencies are added for a view model factory this will be replaced.
 * 
*/

using System.Windows;
using CommodityPredictorUI.ViewModels;

namespace CommodityPredictorUI.Views
{
    // partial as the other part of this class is generated from AnalysisView.xaml
    public partial class AnalysisView : Window
    {
        public AnalysisView()
        {
            // Loads the XAML elements defined in AnalysisView.xaml
            InitializeComponent();

            // Set the DataContext to an instance of the ViewModel.
            // This keeps XAML bindings simple and avoids static resources.
            this.DataContext = new AnalysisVM();
        }
    }
}
/*
 * Code for the Analysis window. Wires the generated XAML UI to its ViewModel.
 *
 *  - Calls InitializeComponent() to build the visual tree from AnalysisView.xaml.
 *  - Sets DataContext = new AnalysisViewModel() so XAML bindings have a source.
 *  - Keeps UI logic out of code - prefers bindings and commands in the ViewModel.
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
            this.DataContext = new AnalysisViewModel();
        }
    }
}
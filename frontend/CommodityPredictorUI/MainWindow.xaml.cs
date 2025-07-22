using Microsoft.Win32;
using System;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Runtime.ConstrainedExecution;
using System.Threading.Tasks;
using System.Windows;

namespace CommodityPredictor
{
    // Partial class for the main window of the WPF app
    public partial class MainWindow : Window
    {
        // HTTP client used to communicate with the FastAPI backend
        private readonly HttpClient _httpClient = new HttpClient
        {
            Timeout = TimeSpan.FromSeconds(30) // Set request timeout to 30 seconds, any longer there's a fault elsewhere
        };

        public MainWindow()
        {
            InitializeComponent();  // Load and initialise UI components defined in the XAML file
        }

        // Event handler triggered when "Upload CSV" button is clicked
        private async void UploadCsvButton_Click(object sender, RoutedEventArgs e)
        {
            // Open a file selection dialog filtered to show only .csv files
            var openFileDialog = new OpenFileDialog
            {
                Filter = "CSV files (*.csv)|*.csv",
                Title = "Select a CSV File"
            };

            // Proceed if a file is chosen. This conditional statement opens the selected file as a stream,
            // wraps its content in a multipart form format for uploading, then sends the file to the
            // backend API's /upload_csv endpoint.
            if (openFileDialog.ShowDialog() == true)
            {
                try
                {
                    using var fileStream = File.OpenRead(openFileDialog.FileName);
                    using var content = new MultipartFormDataContent
                    {
                        { new StreamContent(fileStream), "file", Path.GetFileName(openFileDialog.FileName) }
                    };

                    var response = await _httpClient.PostAsync("http://127.0.0.1:8000/upload_csv", content);

                    if (response.IsSuccessStatusCode)
                    {
                        var result = await response.Content.ReadAsStringAsync();
                        UploadStatusTextBlock.Text = $"Upload successful!\n{result}";
                    }
                    else
                    {
                        UploadStatusTextBlock.Text = $"Upload failed: {response.StatusCode} ({response.ReasonPhrase})";
                    }
                }
                catch (Exception ex)
                {
                    UploadStatusTextBlock.Text = $"Upload error: {ex.Message}";
                }
            }
        }

        // Event handler triggered when "Predict Price" button is clicked
        private async void PredictButton_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                ResultTextBlock.Text = "Processing...";

                // Validate the date format (expects dd/MM/yyyy)
                string rawDate = FutureDateInput.Text.Trim();
                if (!DateTime.TryParseExact(rawDate, "dd/MM/yyyy", CultureInfo.InvariantCulture, DateTimeStyles.None, out DateTime parsedDate))
                {
                    ResultTextBlock.Text = $"Invalid date format. Use dd/MM/yyyy";
                    return;
                }

                // Convert valid date into ISO format (yyyy-MM-dd)
                string isoDate = parsedDate.ToString("yyyy-MM-dd");

                // Parse numeric inputs for rainfall and temperature anomaly
                if (!double.TryParse(RainfallInput.Text, out double rainfall) ||
                    !double.TryParse(TempAnomalyInput.Text, out double tempAnomaly))
                {
                    ResultTextBlock.Text = "Invalid input for rainfall or temperature anomaly.";
                    return;
                }

                // Create a JSON-compatible object to send in the POST request
                var input = new 
                { 
                    date = isoDate, 
                    rainfall, 
                    temp_anomaly = tempAnomaly
                };

                // Send the input data to the backend's /predict endpoint
                var response = await _httpClient.PostAsJsonAsync("http://127.0.0.1:8000/predict", input);
                response.EnsureSuccessStatusCode();

                // Deserialise the prediction result from the response
                var result = await response.Content.ReadFromJsonAsync<PredictionResult>();

                // Display the result to the user
                ResultTextBlock.Text = $"📈 Predicted Price on {rawDate}: £{result.predicted_price:F2}";

                // Clear the form inputs for the next prediction
                RainfallInput.Text = "";
                TempAnomalyInput.Text = "";
                FutureDateInput.Text = "";
            }
            catch (Exception ex)
            {
                ResultTextBlock.Text = $"Error: {ex.Message}";
            }
        }
    }

    // Data class to hold the backend's JSON response for a prediction
    public class PredictionResult
    {
        public double predicted_price { get; set; }
    }
}
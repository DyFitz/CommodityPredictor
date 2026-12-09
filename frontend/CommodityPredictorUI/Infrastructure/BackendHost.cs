/*
 * Starts and supervises the Python backend that serves as the API.
 *
 * Works by:
 * 
 *  1) Finding the backend directory by walking up from the app base path.
 *  2) Finds Conda: the CONDA_EXE variable, the usual install folders, then the PATH.
 *  3) Ensures the Conda environment "commodity-predictor" exists; if not, creates it from backend/environment.yml.
 *  4) Launches the backend with uvicorn via: conda run -n commodity-predictor python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
 *  5) Polls the backend's /openapi.json until it responds with this app's title.
 *  6) On shutdown/Dispose, ends the backend process tree (conda run and the Python process under it).
 *
 * Notes:
 * 
 *  - Cross-platform shell selection (cmd.exe on Windows; bash/sh on Unix) with simple quoting.
 *  - All process starts are non-blocking; output/error are piped to Debug for troubleshooting.
 *  - Health check is a single GET to /openapi.json with a short timeout, and only counts
 *    if the response names this backend, so another program on port 8000 is never mistaken for it.
 *  - Uses time bounded waits for commands to avoid hanging the UI forever.
 *  - Keep this on the UI thread only for creation - the heavy lifting is all async.
 */
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.NetworkInformation;
using System.Text.Json;


namespace CommodityPredictorUI.Infrastructure
{
    /// <summary>
    /// Minimal backend runner:
    /// - Checks conda availability
    /// - Ensures env "commodity-predictor" exists (creates from backend/environment.yml if missing)
    /// - Starts uvicorn via: conda run -n commodity-predictor python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
    /// - Waits for /openapi.json
    /// - Stops the process on exit
    /// </summary>
    internal sealed class BackendHost : IDisposable
    {
        private const string EnvName = "commodity-predictor";
        private const string Host = "127.0.0.1";
        private const int Port = 8000;
        private static readonly Uri HealthUrl = new($"http://{Host}:{Port}/openapi.json");

        // Must match the title passed to FastAPI(...) in backend/app/app.py
        private const string ExpectedApiTitle = "Opus Equi";

        private readonly string _backendDirectory;  // Absolute path to the backend folder
        private Process? _process;

        /// <summary>
        /// Construct a host and locate the backend directory by walking up the folder tree.
        /// Throws if the folder cannot be found within the search depth.
        /// </summary>
        /// <param name = "backendFolderName"> The backend folder name to look for (default "backend"). </param>
        public BackendHost(string backendFolderName = "backend")
        {
            _backendDirectory = FindBackendDir(backendFolderName)
                          ?? throw new DirectoryNotFoundException($"Could not find '{backendFolderName}' folder above the app.");
        }

        /// <summary>
        /// Ensures the backend process is up and healthy.
        /// - No ops if already healthy.
        /// - Verifies Conda exists and the env is available (creating it if needed).
        /// - Starts uvicorn under that env and waits for health.
        /// </summary>
        public async Task EnsureStartedAsync(CancellationToken ct = default)
        {
            // If already running and responding, don't start another instance
            if (await IsHealthyOnceAsync(ct)) return;

            // Something else answering on our port would make uvicorn fail to start, so say so clearly
            if (IsPortInUse())
                throw new InvalidOperationException($"Port {Port} is already used by another program. " +
                                                    "Close that program, or restart the PC, and try again.");

            // 1) Make sure Conda is available
            var conda = FindConda();
            if (!await CommandOkAsync(ShellExe, ShellArgs($"{conda} --version"), _backendDirectory, TimeSpan.FromSeconds(30), ct))
                throw new InvalidOperationException("Conda was not found. Install Miniforge (https://conda-forge.org/download/), " +
                                                    "or run 'conda init cmd.exe' once in your Conda prompt, then restart the app.");

            // 2) Try a quick command in the env to detect whether it exists
            var envOk = await CommandOkAsync(ShellExe, ShellArgs($"{conda} run -n {EnvName} python -V"), _backendDirectory, TimeSpan.FromSeconds(30), ct);

            // 3) If missing create it once from environment.yml
            if (!envOk)
            {
                var envYaml = Path.Combine(_backendDirectory, "environment.yml");
                if (!File.Exists(envYaml))
                    throw new FileNotFoundException("backend/environment.yml not found.", envYaml);

                // Create the environment - allow plenty of time for package downloads
                var createOk = await CommandOkAsync(ShellExe, ShellArgs($"{conda} env create -f \"{envYaml}\" -n {EnvName}"),
                                                    _backendDirectory, TimeSpan.FromMinutes(30), ct);

                if (!createOk)
                    throw new InvalidOperationException("Failed to create Conda environment from environment.yml.");

                // Check again that python can now run on the environment
                envOk = await CommandOkAsync(ShellExe, ShellArgs($"{conda} run -n {EnvName} python -V"), _backendDirectory, TimeSpan.FromSeconds(30), ct);
                if (!envOk)
                    throw new InvalidOperationException("Conda env appears created, but cannot run python in it.");
            }

            // 4) Start uvicorn via conda run (background child process)
            _process = StartBackgroundProcess(ShellExe,
                       ShellArgs($"{conda} run -n {EnvName} python -m uvicorn app.app:app --host {Host} --port {Port}"),
                       _backendDirectory);

            // 5) Wait until healthy or fail after timeout
            var t0 = DateTime.UtcNow;
            var timeout = TimeSpan.FromSeconds(60);
            while (DateTime.UtcNow - t0 < timeout && !ct.IsCancellationRequested)
            {
                if (_process.HasExited)
                    throw new InvalidOperationException("Backend exited before it became healthy. Check environment creation logs.");

                if (await IsHealthyOnceAsync(ct)) return;
                await Task.Delay(300, ct); // Gentle polling cadence
            }
            throw new TimeoutException($"Backend did not become healthy within {timeout.TotalSeconds:N0}s.");
        }

        /// <summary>
        /// Single health probe to /openapi.json.
        /// Returns true only on a success response whose "info.title" is this backend's title -
        /// false on other programs, timeouts and errors.
        /// </summary>
        public static async Task<bool> IsHealthyOnceAsync(CancellationToken ct = default)
        {
            try
            {
                using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
                using var resp = await http.GetAsync(HealthUrl, ct);
                if (!resp.IsSuccessStatusCode) return false;

                await using var body = await resp.Content.ReadAsStreamAsync(ct);
                using var doc = await JsonDocument.ParseAsync(body, cancellationToken: ct);
                return doc.RootElement.TryGetProperty("info", out var info)
                    && info.TryGetProperty("title", out var title)
                    && title.GetString() == ExpectedApiTitle;
            }
            catch { return false; }
        }

        /// <summary>
        /// True when a program is already listening on the backend port.
        /// Called only after the health check failed, so whatever is there is not our backend.
        /// Reads Windows' list of listening ports rather than opening a connection: a refused
        /// connection to localhost takes about 2 seconds on Windows, and abandoning it caused
        /// an "unobserved task exception" error dialog.
        /// </summary>
        private static bool IsPortInUse()
        {
            try
            {
                return IPGlobalProperties.GetIPGlobalProperties()
                                         .GetActiveTcpListeners()
                                         .Any(endpoint => endpoint.Port == Port);
            }
            catch { return false; }
        }

        /// <summary>
        /// Returns the Conda command to run, quoted when it is a full path.
        /// Checks the CONDA_EXE variable, then the usual Miniforge, Miniconda and Anaconda
        /// install folders, and finally falls back to "conda" on the PATH. This lets a fresh
        /// install work even when the installer did not add Conda to the PATH.
        /// </summary>
        private static string FindConda()
        {
            if (!OperatingSystem.IsWindows()) return "conda";

            var candidates = new List<string>();
            var condaExe = Environment.GetEnvironmentVariable("CONDA_EXE");
            if (!string.IsNullOrWhiteSpace(condaExe)) candidates.Add(condaExe);

            var roots = new[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData)
            };
            foreach (var root in roots.Where(r => !string.IsNullOrEmpty(r)))
                foreach (var name in new[] { "miniforge3", "miniconda3", "anaconda3" })
                    candidates.Add(Path.Combine(root, name, "Scripts", "conda.exe"));

            var found = candidates.FirstOrDefault(File.Exists);
            return found is null ? "conda" : $"\"{found}\"";
        }

        /// <summary>
        /// Attempts a graceful stop - falls back to a kill if the process won't exit quickly.
        /// Safe to call multiple times.
        /// </summary>
        /// <summary>
        /// Stops the backend started by this host, including the Python process that
        /// "conda run" starts underneath it.
        ///
        /// Synchronous on purpose: it is called while the app is closing, and an awaited
        /// shutdown could be cut short when the process exits, leaving the backend running
        /// in the background (where a later launch would reuse it, with old code).
        /// The backend keeps no unsaved state, so ending it immediately is safe.
        /// </summary>
        public void Stop()
        {
            if (_process is null) return;
            try
            {
                if (!_process.HasExited)
                {
                    _process.Kill(entireProcessTree: true);
                    _process.WaitForExit(5000);
                }
            }
            catch (Exception ex)
            {
                Debug.WriteLine($"BackendHost.Stop failed: {ex.Message}");
            }
        }

        /// <summary>
        /// Async wrapper kept for existing callers (e.g., the integration tests).
        /// </summary>
        public Task StopAsync(CancellationToken ct = default)
        {
            Stop();
            return Task.CompletedTask;
        }

        /// <summary>
        /// Dispose stops the backend if it is still running.
        /// </summary>
        public void Dispose()
        {
            Stop();
        }

        /// <summary>
        /// Walks up to 8 parent directories from AppDomain.BaseDirectory to find the named backend folder.
        /// Returns the absolute path or null if not found.
        /// </summary>
        private static string? FindBackendDir(string backendFolderName)
        {
            var current = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
            for (int i = 0; i < 8 && current != null; i++)
            {
                var candidate = Path.Combine(current.FullName, backendFolderName);
                if (Directory.Exists(candidate)) return candidate;
                current = current.Parent;
            }
            return null;
        }

        /// <summary>
        /// Selects a shell program appropriate for the OS: cmd.exe on Windows, bash otherwise (falling back to sh).
        /// </summary>
        private static string ShellExe =>
                OperatingSystem.IsWindows() ? "cmd.exe"
                : (File.Exists("/bin/bash") ? "/bin/bash" : "/bin/sh");

        /// <summary>
        /// Formats command line arguments for the chosen shell, handling quoting on Unix.
        /// </summary>
        private static string ShellArgs(string command) =>
                OperatingSystem.IsWindows()
                // "/s /c" plus an outer pair of quotes keeps cmd.exe from stripping the quotes
                // inside the command (needed when the Conda path contains spaces)
                ? "/s /c \"" + command + "\""
                : "-lc \"" + command.Replace("\"", "\\\"") + "\"";

        /// <summary>
        /// Runs a command and returns true when it exits with code 0 within the given timeout.
        /// Cancels/terminates the process if it exceeds the time budget or cancellation is requested.
        /// </summary>
        private static async Task<bool> CommandOkAsync(string fileName, string args, string workingDir, TimeSpan max, CancellationToken ct)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = args,
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            using var process = new Process { StartInfo = psi };
            process.OutputDataReceived += (_, e) => { if (e.Data != null) Debug.WriteLine(e.Data); };
            process.ErrorDataReceived += (_, e) => { if (e.Data != null) Debug.WriteLine("[ERR] " + e.Data); };
            if (!process.Start()) return false;

            // Read both outputs as they arrive. If they were redirected but never read, a chatty
            // command such as "conda env create" could fill the pipe and block until the time-out.
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(max);

            try
            {
                await process.WaitForExitAsync(cts.Token);
                return process.ExitCode == 0;
            }
            catch
            {
                // On timeout/cancel/error, ensure the child is terminated
                try { if (!process.HasExited) process.Kill(true); } catch { }
                return false;
            }
        }

        /// <summary>
        /// Starts a long running background process, wires stdout/stderr to Debug, and returns the Process.
        /// Throws if the process cannot be started.
        /// </summary>
        private static Process StartBackgroundProcess(string fileName, string args, string workingDir)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = args,
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
            process.OutputDataReceived += (_, e) => { if (e.Data != null) Debug.WriteLine(e.Data); };
            process.ErrorDataReceived += (_, e) => { if (e.Data != null) Debug.WriteLine("[ERR] " + e.Data); };

            if (!process.Start())
                throw new InvalidOperationException("Failed to start backend process.");

            // Begin async reads to avoid filling buffers
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            return process;
        }
    }
}
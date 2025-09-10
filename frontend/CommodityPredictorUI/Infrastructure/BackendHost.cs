/*
 * Starts and supervises the Python backend that serves as the API.
 *
 * Works by:
 * 
 *  1) Finding the backend directory by walking up from the app base path.
 *  2) Verifies Conda is available on the path.
 *  3) Ensures the Conda environment "commodity-predictor" exists; if not, creates it from backend/environment.yml.
 *  4) Launches the backend with uvicorn via: conda run -n commodity-predictor python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
 *  5) Polls the backend's /openapi.json until it responds.
 *  6) On shutdown/Dispose, tries to stop the process cleanly - force kills as a last resort.
 *
 * Notes:
 * 
 *  - Cross-platform shell selection (cmd.exe on Windows; bash/sh on Unix) with simple quoting.
 *  - All process starts are non-blocking; output/error are piped to Debug for troubleshooting.
 *  - Health check is a single GET to /openapi.json with a short timeout.
 *  - Uses time bounded waits for commands to avoid hanging the UI forever.
 *  - Keep this on the UI thread only for creation - the heavy lifting is all async.
 */
using System.Diagnostics;
using System.IO;
using System.Net.Http;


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

            // 1) Make sure Conda is available
            if (!await CommandOkAsync(ShellExe, ShellArgs("conda --version"), _backendDirectory, TimeSpan.FromSeconds(30), ct))
                throw new InvalidOperationException("Conda not found in path. Install Anaconda and restart.");

            // 2) Try a quick command in the env to detect whether it exists
            var envOk = await CommandOkAsync(ShellExe, ShellArgs($"conda run -n {EnvName} python -V"), _backendDirectory, TimeSpan.FromSeconds(30), ct);

            // 3) If missing create it once from environment.yml
            if (!envOk)
            {
                var envYaml = Path.Combine(_backendDirectory, "environment.yml");
                if (!File.Exists(envYaml))
                    throw new FileNotFoundException("backend/environment.yml not found.", envYaml);

                // Create the environment - allow plenty of time for package downloads
                var createOk = await CommandOkAsync(ShellExe, ShellArgs($"conda env create -f \"{envYaml}\" -n {EnvName}"),
                                                    _backendDirectory, TimeSpan.FromMinutes(30), ct);

                if (!createOk)
                    throw new InvalidOperationException("Failed to create Conda environment from environment.yml.");

                // Check again that python can now run on the environment
                envOk = await CommandOkAsync(ShellExe, ShellArgs($"conda run -n {EnvName} python -V"), _backendDirectory, TimeSpan.FromSeconds(30), ct);
                if (!envOk)
                    throw new InvalidOperationException("Conda env appears created, but cannot run python in it.");
            }

            // 4) Start uvicorn via conda run (background child process)
            _process = StartBackgroundProcess(ShellExe,
                       ShellArgs($"conda run -n {EnvName} python -m uvicorn app.app:app --host {Host} --port {Port}"),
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
        /// Returns true on any 2xx/3xx response - false on timeouts/errors.
        /// </summary>
        public static async Task<bool> IsHealthyOnceAsync(CancellationToken ct = default)
        {
            try
            {
                using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
                var resp = await http.GetAsync(HealthUrl, ct);
                return resp.IsSuccessStatusCode;
            }
            catch { return false; }
        }

        /// <summary>
        /// Attempts a graceful stop - falls back to a kill if the process won't exit quickly.
        /// Safe to call multiple times.
        /// </summary>
        public async Task StopAsync(CancellationToken ct = default)
        {
            if (_process is null || _process.HasExited) return;

            try { _process.CloseMainWindow(); } catch (InvalidOperationException) { }

            // Wait a short grace period for clean shutdown
            var softTimeout = TimeSpan.FromSeconds(5);
            var exitedCleanly = await Task.WhenAny(_process.WaitForExitAsync(ct),
                                                   Task.Delay(softTimeout, ct)).ConfigureAwait(false)
                                                   == _process.WaitForExitAsync(ct);

            if (exitedCleanly || _process.HasExited) return;

            // Force kill as a last resort (including child processes)
            try
            {
                _process.Kill(entireProcessTree: true);
                await _process.WaitForExitAsync(ct).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                Debug.WriteLine($"BackendHost.Kill failed: {ex.Message}");
            }
        }

        /// <summary>
        /// Dispose stops the backend if it is still running.
        /// </summary>
        public void Dispose()
        {
            if (_process is null) return;

            try { StopAsync().GetAwaiter().GetResult(); } catch { }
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
                ? "/c " + command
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

            using var process = Process.Start(psi);
            if (process == null) return false;

            // Time bounded wait using a TCS and the exited event
            var tcs = new TaskCompletionSource<int>();
            process.EnableRaisingEvents = true;
            process.Exited += (_, __) => { try { tcs.TrySetResult(process.ExitCode); } catch { } };

            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(max);

            try
            {
                var exitCode = await Task.Run(async () =>
                {
                    await tcs.Task.WaitAsync(cts.Token);
                    return tcs.Task.Result;
                }, cts.Token);

                return exitCode == 0;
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
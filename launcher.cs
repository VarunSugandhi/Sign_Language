// Use the same app, settings, and classifier as run.cmd, without a console window.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        bool check = args.Length == 1 && args[0] == "--check";
        try
        {
            string folder = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                         @"BCG586-ASL\venv\Scripts\python.exe");
            string runtime = Path.Combine(folder, "runtime");
            bool portable = Directory.Exists(runtime) || File.Exists(Path.Combine(folder, "START HERE.txt"));
            if (portable)
                python = Path.Combine(runtime, "python.exe");
            if (!File.Exists(python) || !File.Exists(Path.Combine(folder, "app.py")))
                throw new FileNotFoundException(portable
                    ? "Extract the entire ZIP before opening Sign Language.exe. Keep the runtime folder with the app."
                    : "Keep the launcher in the project folder and run setup.ps1 first.");
            var start = new ProcessStartInfo(python, check
                ? "-c \"import app; app.Recognizer(); tracker = app.HandPreview(); tracker.warm_up(); tracker.close()\""
                : "app.py") {
                WorkingDirectory = folder,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            if (portable)
            {
                start.EnvironmentVariables["PYTHONHOME"] = runtime;
                start.EnvironmentVariables["PYTHONPATH"] = folder;
                start.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
                start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            }
            using (Process app = Process.Start(start))
            {
                app.WaitForExit();
                if (app.ExitCode == 0) return 0;
                throw new Exception(portable
                    ? "The app could not run. Extract the entire ZIP into a new folder on a 64-bit Windows computer and try again."
                    : "The app exited unexpectedly. Open run.cmd to see details.");
            }
        }
        catch (Exception error)
        {
            if (!check) MessageBox.Show(error.Message, "Sign Language to Speech");
            return 1;
        }
    }
}

param(
    [string]$Python = ".venv\Scripts\python.exe",
    [string]$OutputDir = "data",
    [int]$CaptureCount = 5
)

& $Python src\pluto_channel_recorder.py --class_name WIFI --preset wifi --output_dir $OutputDir --capture_count $CaptureCount
param(
    [string]$Python = ".venv\Scripts\python.exe",
    [string]$OutputDir = "data",
    [int]$CaptureCount = 5,
    [int]$ScanStartHz = 700000000,
    [int]$ScanStopHz = 2700000000,
    [int]$ScanStepHz = 5000000
)

& $Python src\pluto_channel_recorder.py --class_name LTE --preset lte --output_dir $OutputDir --capture_count $CaptureCount --scan_start_hz $ScanStartHz --scan_stop_hz $ScanStopHz --scan_step_hz $ScanStepHz
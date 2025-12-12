# Change to the script directory to ensure relative paths are correct
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $scriptDir

$spDir = Join-Path $scriptDir "data\LBT"
if (-not (Test-Path $spDir)) {
    Write-Error "Directory does not exist: $spDir"
    exit 1
}

# Get all .sp files and sort by name
$files = Get-ChildItem -Path $spDir -Filter "*.sp" -File | Sort-Object Name

if ($files.Count -eq 0) {
    Write-Host "No .sp files found in $spDir"
    exit 0
}

# parallelism: number of concurrent processes (adjustable)
$parallelism = 26
# build device list with half on cuda:0 and half on cuda:1
$half = [int][math]::Ceiling($parallelism / 2)
$devices = @()
for ($d = 0; $d -lt $parallelism; $d++) {
    if ($d -lt $half) { $devices += "cuda:0" } else { $devices += "cuda:1" }
}

# track total failures across all batches
$total_failures = 0

# process files in batches of $parallelism
for ($i = 0; $i -lt $files.Count; $i += $parallelism) {
    $end = [math]::Min($i + $parallelism - 1, $files.Count - 1)
    $batch = $files[$i..$end]
    $procs = @()

    Write-Host "Starting batch $([int]($i/$parallelism) + 1): files $($i) .. $($end)"

    for ($j = 0; $j -lt $batch.Count; $j++) {
        $f = $batch[$j]
        $relPath = Join-Path "data\LBT" $f.Name
        # choose device for this slot (balanced across cuda:0 and cuda:1)
        $device = $devices[$j]

        Write-Host "  Launching $($f.Name) on $device ..."
        $args = @(
            "main.py"
            "--device=$device"
            "--batch-size=20"
            "--epochs=300"
            "--gamma1=0.1"
            "--gamma2=0.2"
            "--tau=0.1"
            "--reg-lambda=1e-6"
            "--lr=0.1"
            "--save-every=100"
            "--n-iter=100000"
            "--n_pos=30"
            "--theta-forward-constraints"
            "--data-file", $relPath
        )

        # Start process (non-blocking) and collect Process object
        $proc = Start-Process -FilePath "python" -ArgumentList $args -WorkingDirectory $scriptDir -NoNewWindow -PassThru
        $procs += $proc
    }

    # Wait for all processes in this batch to finish
    $pids = $procs | ForEach-Object { $_.Id }
    if ($pids.Count -gt 0) {
        Wait-Process -Id $pids
    }

    # Check exit codes; record failures but continue execution
    $batch_failures = 0
    foreach ($proc in $procs) {
        try {
            $exit = $proc.ExitCode
        } catch {
            try {
                $p = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
                $exit = if ($p) { $p.ExitCode } else { 0 }
            } catch {
                $exit = 0
            }
        }
        if ($exit -ne 0) {
            Write-Host "  [WARN] Process Id $($proc.Id) for file failed with exit code $exit. Ignoring and continuing." -ForegroundColor Yellow
            $batch_failures++
        } else {
            Write-Host "  Process Id $($proc.Id) finished successfully."
        }
    }
    $total_failures += $batch_failures

    # small pause between batches
    Start-Sleep -Seconds 1
}

Write-Host "All files have been processed (parallel execution)."
if ($total_failures -gt 0) {
    Write-Host "Total failed child processes: $total_failures" -ForegroundColor Yellow
} else {
    Write-Host "No child process failures detected."
}

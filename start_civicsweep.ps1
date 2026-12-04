<#
.SYNOPSIS
    One-command CivicSweep-AI launcher (backend + dashboard preview + health checks).

.DESCRIPTION
    Starts the FastAPI backend and the Vite frontend preview, waits until both
    answer HTTP 200, opens the dashboard in the default browser and prints the
    exact command for the interactive 5-beat demo.

    The script owns both child processes: pressing Ctrl+C (or closing the
    window) terminates them cleanly through a try/finally block, so no orphan
    uvicorn or node processes are left behind.

.PARAMETER Offline
    Set CIVICSWEEP_OFFLINE=1 so route optimization never touches the network
    (it uses backend/data/bengaluru_osrm_cache.json). Defaults to $true.

.PARAMETER Dev
    Use the Vite dev server (port 5173, hot reload) instead of the production
    preview build (port 4173).

.PARAMETER DemoDb
    Use the isolated demo database outputs/civicsweep_demo.db (default $true).
    Pass -DemoDb $false to share outputs/civicsweep.db instead.

.PARAMETER BackendPort
    Port for the FastAPI backend (default 8000).

.PARAMETER FrontendPort
    Port for the Vite preview/dev server (default 4173, or 5173 in -Dev mode).

.PARAMETER NoBrowser
    Do not open the browser automatically.

.PARAMETER DemoController
    Also launch demo.live_stage_controller (with --warmup) directly in this
    terminal after backend + dashboard are healthy, so the entire stage demo
    runs from one command and cleans up all processes on exit.

.PARAMETER NoWarmup
    Skip --warmup when used with -DemoController.

.PARAMETER NoWindow
    Pass --no-window to demo.live_stage_controller when used with -DemoController.

.EXAMPLE
    .\start_civicsweep.ps1
    .\start_civicsweep.ps1 -DemoController
    .\start_civicsweep.ps1 -Dev
    .\start_civicsweep.ps1 -Offline:$false -BackendPort 8100
#>
[CmdletBinding()]
param(
    [switch]$Dev,
    [bool]$DemoDb = $true,
    [switch]$NoBrowser,
    [switch]$DemoController,
    [switch]$NoWarmup,
    [switch]$NoWindow,
    [ValidateRange(1, 65535)][int]$BackendPort = 8000,
    [ValidateRange(1, 65535)][int]$FrontendPort = 0,
    [bool]$Offline = $true
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $RepoRoot

$LocalVenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$FallbackPython = 'D:\MLops\.venv\Scripts\python.exe'
if (Test-Path $LocalVenvPython) {
    $PythonExe = $LocalVenvPython
} elseif (Test-Path $FallbackPython) {
    $PythonExe = $FallbackPython
} else {
    Write-Error "Python interpreter not found at $LocalVenvPython or $FallbackPython. Run .\setup_laptop.ps1 first."
    exit 1
}
$FrontendDir = Join-Path $RepoRoot 'frontend'
$BackendUrl = "http://127.0.0.1:$BackendPort"

if ($FrontendPort -eq 0) {
    $FrontendPort = if ($Dev) { 5173 } else { 4173 }
}
$FrontendUrl = "http://127.0.0.1:$FrontendPort"

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if ($Offline) {
    $env:CIVICSWEEP_OFFLINE = '1'
} else {
    $env:CIVICSWEEP_OFFLINE = '0'
}
$env:CIVICSWEEP_DEMO_MODE = '1'

if ($DemoDb) {
    $env:CIVICSWEEP_DB_PATH = (Join-Path $RepoRoot 'outputs\civicsweep_demo.db')
} else {
    $env:CIVICSWEEP_DB_PATH = (Join-Path $RepoRoot 'outputs\civicsweep.db')
}

Write-Host ''
Write-Host '  CivicSweep-AI  |  Saturday demo launcher' -ForegroundColor Cyan
Write-Host "  Repo            : $RepoRoot"
Write-Host "  Python          : $PythonExe"
Write-Host "  Backend         : $BackendUrl"
Write-Host "  Dashboard       : $FrontendUrl"
Write-Host "  Offline mode    : $Offline (CIVICSWEEP_OFFLINE=$($env:CIVICSWEEP_OFFLINE))"
Write-Host "  Demo mode       : on (CIVICSWEEP_DEMO_MODE=1)"
Write-Host "  Demo database   : $($env:CIVICSWEEP_DB_PATH)"
Write-Host ''

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python interpreter not found at $PythonExe"
    exit 1
}

# ---------------------------------------------------------------------------
# Child process management
# ---------------------------------------------------------------------------
$backendProcess = $null
$frontendProcess = $null

function Get-DescendantProcessIds {
    param([Parameter(Mandatory = $true)][int]$RootProcessId)
    # Collect every descendant PID (npm.cmd -> node -> node -> vite ...).
    $result = New-Object System.Collections.Generic.List[int]
    try {
        $all = @(Get-CimInstance Win32_Process -ErrorAction Stop)
    } catch {
        Write-Verbose "Get-DescendantProcessIds: $($_.Exception.Message)"
        return $result
    }
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($RootProcessId)
    while ($queue.Count -gt 0) {
        $current = [int]$queue.Dequeue()
        foreach ($child in $all) {
            if ([int]$child.ParentProcessId -eq $current) {
                $childId = [int]$child.ProcessId
                if (-not $result.Contains($childId)) {
                    $result.Add($childId)
                    $queue.Enqueue($childId)
                }
            }
        }
    }
    return $result
}

function Stop-ChildProcess {
    param([Parameter(ValueFromPipeline = $true)]$Process)
    if ($null -eq $Process) { return }
    $rootId = $Process.Id
    # Collect the tree BEFORE killing anything: once the npm wrapper exits its
    # node child keeps the dashboard port bound, so the descendants have to be
    # resolved explicitly (killing only the direct child would leak them).
    $descendants = @(Get-DescendantProcessIds -RootProcessId $rootId)
    if ($descendants.Count -gt 0) {
        Write-Host "  Stopping process tree of PID $rootId (PIDs: $($descendants -join ', '))..."
    }
    # Kill the leaves first, then the root.
    foreach ($target in ($descendants | Sort-Object -Descending)) {
        try {
            Stop-Process -Id $target -Force -ErrorAction SilentlyContinue
        } catch {
            Write-Verbose "Stop-ChildProcess: $($_.Exception.Message)"
        }
    }
    try {
        if (-not $Process.HasExited) {
            Write-Host "  Stopping PID $rootId ($($Process.ProcessName))..."
            Stop-Process -Id $rootId -Force -ErrorAction SilentlyContinue
            $Process.WaitForExit(5000) | Out-Null
        }
    } catch {
        Write-Verbose "Stop-ChildProcess: $($_.Exception.Message)"
    }
    # Final sweep: anything that survived (e.g. re-parented node child).
    foreach ($target in $descendants) {
        if (Get-Process -Id $target -ErrorAction SilentlyContinue) {
            Stop-Process -Id $target -Force -ErrorAction SilentlyContinue
        }
    }
}

function Assert-PortFree {
    param(
        [Parameter(Mandatory = $true)][int]$Port,
        [Parameter(Mandatory = $true)][string]$ServiceName
    )
    $listeners = @(
        [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
            Where-Object { $_.Port -eq $Port }
    )
    if ($listeners.Count -gt 0) {
        $ownerMsg = ''
        try {
            $conns = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
            if ($conns.Count -gt 0) {
                $pids = ($conns | Select-Object -ExpandProperty OwningProcess -Unique) -join ', '
                $ownerMsg = " (PID: $pids)"
            }
        } catch {}
        throw "$ServiceName port $Port is already in use$ownerMsg. Stop the existing process and re-run."
    }
}

function Wait-ForHttpOk {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [int]$TimeoutSeconds = 90,
        $Process = $null
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($null -ne $Process -and $Process.HasExited) {
            return $false
        }
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 4
            if ($response.StatusCode -eq 200) { return $true }
        } catch {
            # Service not up yet - keep polling.
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

try {
    Assert-PortFree -Port $BackendPort -ServiceName 'Backend'
    Assert-PortFree -Port $FrontendPort -ServiceName 'Frontend'

    # -----------------------------------------------------------------------
    # Backend
    # -----------------------------------------------------------------------
    Write-Host '  Starting FastAPI backend...' -ForegroundColor Yellow
    $backendProcess = Start-Process -FilePath $PythonExe `
        -ArgumentList '-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', "$BackendPort" `
        -WorkingDirectory $RepoRoot -PassThru -NoNewWindow
    Write-Host "  Backend PID: $($backendProcess.Id)"

    # -----------------------------------------------------------------------
    # Frontend
    # -----------------------------------------------------------------------
    Push-Location $FrontendDir
    try {
        if ($Dev) {
            Write-Host '  Starting Vite dev server...' -ForegroundColor Yellow
            $frontendProcess = Start-Process -FilePath 'npm.cmd' `
                -ArgumentList 'run', 'dev', '--', '--host', '127.0.0.1', '--port', "$FrontendPort", '--strictPort' `
                -WorkingDirectory $FrontendDir -PassThru -NoNewWindow
        } else {
            $distIndex = Join-Path $FrontendDir 'dist\index.html'
            if (-not (Test-Path $distIndex)) {
                Write-Host '  frontend/dist missing - building production bundle...' -ForegroundColor Yellow
                & npm.cmd run build
                if ($LASTEXITCODE -ne 0) {
                    throw "npm run build failed with exit code $LASTEXITCODE"
                }
            } else {
                Write-Host '  frontend/dist present - skipping build.' -ForegroundColor DarkGray
            }
            Write-Host '  Starting Vite preview server...' -ForegroundColor Yellow
            $frontendProcess = Start-Process -FilePath 'npm.cmd' `
                -ArgumentList 'run', 'preview', '--', '--host', '127.0.0.1', '--port', "$FrontendPort", '--strictPort' `
                -WorkingDirectory $FrontendDir -PassThru -NoNewWindow
        }
    } finally {
        Pop-Location
    }
    Write-Host "  Frontend PID: $($frontendProcess.Id)"

    # -----------------------------------------------------------------------
    # Health checks
    # -----------------------------------------------------------------------
    Write-Host '  Waiting for the backend health endpoint...' -ForegroundColor Yellow
    if (-not (Wait-ForHttpOk -Url "$BackendUrl/api/health" -TimeoutSeconds 90 -Process $backendProcess)) {
        throw "Backend did not become healthy at $BackendUrl/api/health within 90s"
    }
    Write-Host '  Backend healthy.' -ForegroundColor Green

    Write-Host '  Waiting for the dashboard...' -ForegroundColor Yellow
    if (-not (Wait-ForHttpOk -Url $FrontendUrl -TimeoutSeconds 90 -Process $frontendProcess)) {
        throw "Dashboard did not respond at $FrontendUrl within 90s"
    }
    Write-Host '  Dashboard ready.' -ForegroundColor Green

    # -----------------------------------------------------------------------
    # Browser + handoff instructions (or integrated DemoController)
    # -----------------------------------------------------------------------
    if (-not $NoBrowser) {
        Start-Process $FrontendUrl | Out-Null
        Write-Host "  Opened $FrontendUrl in the default browser." -ForegroundColor Green
    }

    Write-Host ''
    Write-Host '  ------------------------------------------------------------------' -ForegroundColor DarkCyan
    Write-Host '   CivicSweep-AI is live.' -ForegroundColor Green
    Write-Host "   Dashboard : $FrontendUrl" -ForegroundColor Green
    Write-Host "   Backend   : $BackendUrl/api/health" -ForegroundColor Green
    Write-Host '  ------------------------------------------------------------------' -ForegroundColor DarkCyan
    Write-Host ''

    if ($DemoController) {
        $controllerArgs = @('-m', 'demo.live_stage_controller', '--api-url', $BackendUrl)
        if (-not $NoWarmup) { $controllerArgs += '--warmup' }
        if ($NoWindow) { $controllerArgs += '--no-window' }
        Write-Host '  Launching Live Stage Controller in this terminal...' -ForegroundColor Cyan
        & $PythonExe @controllerArgs
    } else {
        Write-Host '  Start the live stage controller in a SECOND terminal:' -ForegroundColor Cyan
        Write-Host "   & '$PythonExe' -m demo.live_stage_controller --api-url $BackendUrl --warmup" -ForegroundColor White
        Write-Host ''
        Write-Host '  Or run in one terminal next time with:' -ForegroundColor DarkGray
        Write-Host '   .\start_civicsweep.ps1 -DemoController' -ForegroundColor DarkGray
        Write-Host ''
        Write-Host '  Press Ctrl+C here to stop both services.' -ForegroundColor Yellow
        Write-Host ''

        # Keep the launcher alive while the children run.
        while ($true) {
            if ($backendProcess.HasExited) {
                Write-Host "  Backend exited (code $($backendProcess.ExitCode))." -ForegroundColor Red
                break
            }
            if ($frontendProcess.HasExited) {
                Write-Host "  Frontend exited (code $($frontendProcess.ExitCode))." -ForegroundColor Red
                break
            }
            Start-Sleep -Seconds 1
        }
    }
}
catch {
    Write-Host ''
    Write-Host "  ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
finally {
    Write-Host ''
    Write-Host '  Shutting down CivicSweep-AI...' -ForegroundColor Yellow
    Stop-ChildProcess -Process $frontendProcess
    Stop-ChildProcess -Process $backendProcess
    Write-Host '  Stopped. No orphan processes left behind.' -ForegroundColor Green
}

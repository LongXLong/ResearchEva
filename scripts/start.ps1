# ResearchEva local workbench: service launcher.
# Usage: scripts\start.ps1
#   Optional arguments:
#     -BackendPort 8010 / -AdminPort 8011 / -FrontendPort 5174   Explicit ports (defaults shown).
#     -NoBrowser          Start services without opening the browser.
#   Notes:
#     - All services bind to loopback (127.0.0.1).
#     - Port conflicts report their owner; never kill unrelated processes or silently change ports.
#     - Recover missing services without stopping a healthy backend or interrupting assessments.
#     - Startup needs no LLM configuration; add connections on the Model connections page.
#     - Stop with scripts\stop.ps1; use -Force to stop a backend with active assessments.
#     - Background windows are hidden; logs go to <data directory>\logs\.

param(
    [int]$BackendPort = 0,
    [int]$AdminPort = 0,
    [int]$FrontendPort = 0,
    [switch]$NoBrowser
)

. (Join-Path $PSScriptRoot 'common.ps1')

$repo = Get-RepoRoot
# Load integration\local.env first so that data-directory and retrieval settings
# resolve consistently with stop.ps1 and doctor.ps1 for sessions, logs, and administration.
$appliedKeys = @(Import-LocalEnvFile $repo)
$portsWereSpecified = ($BackendPort -gt 0) -or ($AdminPort -gt 0) -or ($FrontendPort -gt 0)
if ($BackendPort -le 0) { $BackendPort = $script:BACKEND_PORT_DEFAULT }
if ($AdminPort -le 0) { $AdminPort = $script:ADMIN_PORT_DEFAULT }
if ($FrontendPort -le 0) { $FrontendPort = $script:FRONTEND_PORT_DEFAULT }
$venvPython = Get-VenvPython $repo
$dataDir = Get-DataDir $repo
$logDir = Get-LogDir $repo
$frontendDir = Join-Path $repo 'frontend'
$viteJs = Join-Path $frontendDir 'node_modules\vite\bin\vite.js'

Write-Host "ResearchEva local workbench startup"
Write-Host "Repository: $repo"

function Test-BackendHealthy {
    param([int]$Port)
    if (-not (Test-PortBusy -Port $Port)) { return $false }
    return (Wait-HttpReady -Url "http://127.0.0.1:$Port/api/runtime/readiness" -TimeoutSeconds 5)
}

function Test-FrontendHealthy {
    param([int]$Port)
    if (-not (Test-PortBusy -Port $Port)) { return $false }
    return (Wait-HttpReady -Url "http://127.0.0.1:$Port/plan5/index.html" -TimeoutSeconds 5)
}

function Show-LogTail {
    param([string[]]$LogFiles)
    foreach ($lf in $LogFiles) {
        if ((Test-Path $lf) -and ((Get-Item $lf).Length -gt 0)) {
            Write-Host "----- Last 15 lines of $(Split-Path $lf -Leaf) -----" -ForegroundColor DarkGray
            (Get-Content $lf -Tail 15) | Write-Host -ForegroundColor DarkGray
        }
    }
}

function New-FrontendProcess {
    # Start a frontend process; return @{ Proc = ...; StartedAt = ...; OutLog; ErrLog }.
    param([int]$Port, [int]$BackendPortForProxy, [string]$Stamp)
    $frontendOutLog = Join-Path $logDir "frontend-$Stamp.out.log"
    $frontendErrLog = Join-Path $logDir "frontend-$Stamp.err.log"
    $env:RESEARCH_EVA_BACKEND_PORT = [string]$BackendPortForProxy
    $env:RESEARCH_EVA_FRONTEND_PORT = [string]$Port
    $proc = Start-Process -FilePath 'node' `
        -ArgumentList @("`"$viteJs`"") `
        -WorkingDirectory $frontendDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput $frontendOutLog `
        -RedirectStandardError $frontendErrLog `
        -PassThru
    if (-not $proc -or $proc.Id -le 0) {
        throw 'Failed to create frontend process (Node missing or unable to start).'
    }
    return @{ Proc = $proc; StartedAt = $proc.StartTime.ToString('o'); OutLog = $frontendOutLog; ErrLog = $frontendErrLog }
}

function Set-BackendChildEnv {
    # Prepare backend environment: prioritize project entry points; set administration port and trusted origins.
    param([int]$AdminPortValue, [int]$FrontendPortValue)
    $env:PATH = (Split-Path $venvPython) + [System.IO.Path]::PathSeparator + $env:PATH
    $env:PYTHONUNBUFFERED = '1'
    $env:RESEARCH_EVA_ADMIN_PORT = [string]$AdminPortValue
    $env:RESEARCH_EVA_ADMIN_ORIGINS = @(
        "http://127.0.0.1:$FrontendPortValue", "http://localhost:$FrontendPortValue",
        'http://127.0.0.1:5174', 'http://localhost:5174',
        'http://127.0.0.1:5173', 'http://localhost:5173',
        'http://127.0.0.1:5175', 'http://localhost:5175',
        'http://127.0.0.1:4173', 'http://localhost:4173'
    ) -join ','
}

# ---------- 1. Reuse and partial recovery ----------
# Require both process identity (PID, start time, command line) and HTTP health.
# Never stop a healthy backend; recover a missing frontend without interrupting assessments.
$session = Read-StartSession $repo
if ($session) {
    $backendAlive = Test-SessionProcessAlive -RepoRoot $repo -ProcessId ([int]$session.backendPid) -StartedAt $session.backendStartedAt -Pattern "*$repo*"
    $frontendAlive = Test-SessionProcessAlive -RepoRoot $repo -ProcessId ([int]$session.frontendPid) -StartedAt $session.frontendStartedAt -Pattern "*$repo*"
    $backendHealthy = $false; $frontendHealthy = $false
    if ($backendAlive) { $backendHealthy = Test-BackendHealthy -Port ([int]$session.backendPort) }
    if ($frontendAlive) { $frontendHealthy = Test-FrontendHealthy -Port ([int]$session.frontendPort) }

    $sBackendPort = [int]$session.backendPort
    $sAdminPort = [int]$session.adminPort
    $sFrontendPort = [int]$session.frontendPort

    if ($backendAlive -and -not $backendHealthy) {
        Write-Fail "Backend PID $($session.backendPid) is alive but failed its health check (127.0.0.1:$sBackendPort)." 'It may be starting or stalled. Retry scripts\start.ps1 later, or explicitly stop it with scripts\stop.ps1 -Force (interrupts active assessments).'
    }

    # Do not migrate live services to different ports automatically.
    if ($backendHealthy -and $portsWereSpecified -and ($BackendPort -ne $sBackendPort -or $AdminPort -ne $sAdminPort -or $FrontendPort -ne $sFrontendPort)) {
        Write-Fail "Workbench is running on backend 127.0.0.1:$sBackendPort and frontend 127.0.0.1:$sFrontendPort, which differ from the requested ports." "To change ports, run scripts\stop.ps1 -Force and restart with new ports (interrupts active assessments). Otherwise omit port arguments to reuse the session."
    }

    if ($backendHealthy -and $frontendHealthy) {
        Write-Notice "Workbench already running (backend PID $($session.backendPid), frontend PID $($session.frontendPid)); no duplicate processes started."
        if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$sFrontendPort/plan5/" }
        Write-Host 'Stop with: scripts\stop.ps1'
        exit 0
    }

    if ($backendHealthy -and -not $frontendHealthy) {
        # ---------- 1a. Recover only the frontend ----------
        Write-Notice "Backend is healthy (PID $($session.backendPid)); recovering only the missing frontend without interrupting assessments."
        if ($frontendAlive) {
            # The frontend holds no task state; stale processes can be cleaned up.
            $null = taskkill /PID ([int]$session.frontendPid) /T /F 2>&1
            Start-Sleep -Milliseconds 500
        }
        if (Test-PortBusy -Port $sFrontendPort) {
            $owners = Get-ListeningPid -Port $sFrontendPort
            Write-Fail "Frontend port $sFrontendPort is occupied by another process (PID: $($owners -join ', '))." 'Free the port, or run scripts\stop.ps1 -Force and restart with different ports.'
        }
        if (-not (Test-Path $viteJs)) {
            Write-Fail 'Frontend dependencies are missing (frontend\node_modules\vite).' 'Run scripts\setup.ps1, then retry.'
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        try {
            $fe = New-FrontendProcess -Port $sFrontendPort -BackendPortForProxy $sBackendPort -Stamp $stamp
        } catch {
            # Keep the reused backend and session unchanged; no new frontend exists to clean up.
            Write-Fail "Frontend process creation failed: $($_.Exception.Message). Backend and session remain unchanged." 'Check frontend\node_modules (repair with scripts\setup.ps1 -ForceFrontend if needed), then retry.'
        }
        Write-Host "    New frontend PID $($fe.Proc.Id); log: $($fe.OutLog)"
        Write-Step 'Wait for frontend readiness'
        if (-not (Wait-HttpReady -Url "http://127.0.0.1:$sFrontendPort/plan5/index.html" -TimeoutSeconds 90)) {
            # Clean up only the newly started frontend; never touch the reused backend.
            try { taskkill /PID $fe.Proc.Id /T /F 2>&1 | Out-Null } catch { }
            $tail = Show-LogTail -LogFiles @($fe.ErrLog, $fe.OutLog)
            Write-Fail "Frontend did not become ready within 90 seconds (127.0.0.1:$sFrontendPort). New frontend stopped; backend remains running. $tail" "Full logs: $logDir"
        }
        # Update only frontend session fields; roll back the new frontend if writing fails.
        try {
            Save-StartSession -RepoRoot $repo -BackendPid ([int]$session.backendPid) -FrontendPid $fe.Proc.Id -Info @{
                backendPort = $sBackendPort; frontendPort = $sFrontendPort; adminPort = $sAdminPort
                backendLog = [string]$session.backendLog; frontendLog = $fe.OutLog
                backendStartedAt = [string]$session.backendStartedAt; frontendStartedAt = $fe.StartedAt
            } | Out-Null
        } catch {
            try { taskkill /PID $fe.Proc.Id /T /F 2>&1 | Out-Null } catch { }
            Write-Fail 'Session update failed. New frontend stopped; backend remains running.' "Check write access to $(Get-RuntimeDir $repo)."
        }
        Write-Ok "Frontend restored: http://127.0.0.1:$sFrontendPort/plan5/ (backend PID $($session.backendPid) unchanged)"
        if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$sFrontendPort/plan5/" }
        exit 0
    }

    if (-not $backendHealthy -and $frontendHealthy) {
        # ---------- 1b. Recover only the backend ----------
        Write-Notice "Frontend is healthy (PID $($session.frontendPid)); recovering only the missing backend."
        if ($backendAlive) {
            # An unresponsive backend may still have active tasks; require explicit intent to stop it.
            Write-Fail 'Backend is alive but unresponsive; cannot safely recover in place.' 'Run scripts\stop.ps1 -Force to stop it explicitly (interrupts active assessments), then scripts\start.ps1.'
        }
        if (-not (Test-Path $venvPython)) {
            Write-Fail 'Project virtual environment is missing (.venv\Scripts\python.exe).' 'Run scripts\setup.ps1 first.'
        }
        if (Test-PortBusy -Port $sBackendPort) {
            $owners = Get-ListeningPid -Port $sBackendPort
            Write-Fail "Backend port $sBackendPort is occupied (PID: $($owners -join ', '))." 'Free the port, or run scripts\stop.ps1 and restart with different ports.'
        }
        if (Test-PortBusy -Port $sAdminPort) {
            $owners = Get-ListeningPid -Port $sAdminPort
            Write-Fail "Model administration port $sAdminPort is occupied (PID: $($owners -join ', '))." 'Free the port, or run scripts\stop.ps1 and restart with different ports.'
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $backendOutLog = Join-Path $logDir "backend-$stamp.out.log"
        $backendErrLog = Join-Path $logDir "backend-$stamp.err.log"
        Set-BackendChildEnv -AdminPortValue $sAdminPort -FrontendPortValue $sFrontendPort
        $beProc = Start-Process -FilePath $venvPython `
            -ArgumentList @('-m', 'uvicorn', 'research_eva.api:app', '--host', '127.0.0.1', '--port', "$sBackendPort") `
            -WorkingDirectory $repo `
            -WindowStyle Hidden `
            -RedirectStandardOutput $backendOutLog `
            -RedirectStandardError $backendErrLog `
            -PassThru
        if (-not $beProc -or $beProc.Id -le 0) {
            Write-Fail 'Failed to create backend process.' "See logs: $logDir"
        }
        Write-Host "    New backend PID $($beProc.Id); log: $backendOutLog"
        Write-Step 'Wait for backend readiness'
        if (-not (Wait-HttpReady -Url "http://127.0.0.1:$sBackendPort/api/runtime/readiness" -TimeoutSeconds 120)) {
            try { taskkill /PID $beProc.Id /T /F 2>&1 | Out-Null } catch { }
            Show-LogTail -LogFiles @($backendErrLog, $backendOutLog)
            Write-Fail "Backend did not become ready within 120 seconds (127.0.0.1:$sBackendPort). New backend stopped; frontend remains running." "Full logs: $logDir; see README troubleshooting."
        }
        try {
            Save-StartSession -RepoRoot $repo -BackendPid $beProc.Id -FrontendPid ([int]$session.frontendPid) -Info @{
                backendPort = $sBackendPort; frontendPort = $sFrontendPort; adminPort = $sAdminPort
                backendLog = $backendOutLog; frontendLog = [string]$session.frontendLog
                backendStartedAt = $beProc.StartTime.ToString('o'); frontendStartedAt = [string]$session.frontendStartedAt
            } | Out-Null
        } catch {
            try { taskkill /PID $beProc.Id /T /F 2>&1 | Out-Null } catch { }
            Write-Fail 'Session update failed. New backend stopped; frontend remains running.' "Check write access to $(Get-RuntimeDir $repo)."
        }
        Write-Ok "Backend restored: http://127.0.0.1:$sBackendPort/api/runtime/readiness (frontend PID $($session.frontendPid) unchanged)"
        if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$sFrontendPort/plan5/" }
        exit 0
    }

    # An unhealthy frontend has no task state; clean it up before a full restart if the backend is also unavailable.
    if ($frontendAlive -and -not $frontendHealthy) {
        $null = taskkill /PID ([int]$session.frontendPid) /T /F 2>&1
        Write-Host "    Stopped unresponsive frontend PID $($session.frontendPid)."
        Start-Sleep -Milliseconds 500
    }
}

# ---------- 2. Lightweight prerequisite checks ----------
Write-Step 'Prerequisite checks'
if (-not (Test-Path $venvPython)) {
    Write-Fail 'Project virtual environment is missing (.venv\Scripts\python.exe).' 'Run scripts\setup.ps1 first.'
}
if (-not (Test-Path $viteJs)) {
    Write-Fail 'Frontend dependencies are missing (frontend\node_modules\vite).' 'Run scripts\setup.ps1 first.'
}
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Write-Ok 'Virtual environment and frontend dependencies exist'

# ---------- 3. Port availability ----------
$portOwners = @(
    @{ Port = $BackendPort; Name = 'Main API' },
    @{ Port = $AdminPort; Name = 'Model administration' },
    @{ Port = $FrontendPort; Name = 'Frontend' }
)
foreach ($p in $portOwners) {
    if (Test-PortBusy -Port $p.Port) {
        $owners = Get-ListeningPid -Port $p.Port
        $desc = ''
        foreach ($opid in $owners) {
            $cmdline = Get-ProcessCommandLine -ProcessId $opid
            if ($cmdline -like "*$repo*") { $desc += "PID $opid (this project; try scripts\stop.ps1)" }
            elseif ($cmdline -like '*research_eva.api:app*') { $desc += "PID $opid (project backend started elsewhere; stop it from that environment)" }
            else { $desc += "PID $opid (another application)" }
        }
        Write-Fail "$($p.Name) port $($p.Port) is occupied: $desc" 'For a project session, run scripts\stop.ps1. Otherwise stop the owning application or explicitly select different ports with -BackendPort/-AdminPort/-FrontendPort.'
    }
}
Write-Ok "Ports $BackendPort / $AdminPort / $FrontendPort are available"

# ---------- 4. Project configuration (loaded at script startup) ----------
if ($appliedKeys.Count -gt 0) {
    Write-Ok "Loaded variable names from integration\local.env: $($appliedKeys -join ', ') (existing process variables take precedence; values are hidden)"
} else {
    Write-Host '-- integration\local.env not loaded (optional configuration, including retrieval credentials)'
}

# ---------- 5. Start backend ----------
Write-Step "Start backend (127.0.0.1:$BackendPort; model administration 127.0.0.1:$AdminPort)"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backendOutLog = Join-Path $logDir "backend-$stamp.out.log"
$backendErrLog = Join-Path $logDir "backend-$stamp.err.log"

Set-BackendChildEnv -AdminPortValue $AdminPort -FrontendPortValue $FrontendPort

$backendProc = Start-Process -FilePath $venvPython `
    -ArgumentList @('-m', 'uvicorn', 'research_eva.api:app', '--host', '127.0.0.1', '--port', "$BackendPort") `
    -WorkingDirectory $repo `
    -WindowStyle Hidden `
    -RedirectStandardOutput $backendOutLog `
    -RedirectStandardError $backendErrLog `
    -PassThru
if (-not $backendProc -or $backendProc.Id -le 0) {
    Write-Fail 'Failed to create backend process (Python could not start).' "Check $venvPython or rerun scripts\setup.ps1."
}
$backendStartedAt = $backendProc.StartTime.ToString('o')
Write-Host "    Backend PID $($backendProc.Id); logs: $backendOutLog / $backendErrLog"

Write-Step 'Wait for backend readiness'
if (-not (Wait-HttpReady -Url "http://127.0.0.1:$BackendPort/api/runtime/readiness" -TimeoutSeconds 120)) {
    if ($backendProc.HasExited) {
        Write-Host "Backend exited (exit code $($backendProc.ExitCode))." -ForegroundColor Red
    }
    # Clean up only the newly started backend.
    try { taskkill /PID $backendProc.Id /T /F 2>&1 | Out-Null } catch { }
    Show-LogTail -LogFiles @($backendErrLog, $backendOutLog)
    Write-Fail "Backend did not become ready within 120 seconds (127.0.0.1:$BackendPort)." "Full logs: $logDir; see README troubleshooting."
}
Write-Ok "Backend ready: http://127.0.0.1:$BackendPort/api/runtime/readiness"

# ---------- 6. Start frontend ----------
Write-Step "Start frontend (127.0.0.1:$FrontendPort)"
try {
    $fe = New-FrontendProcess -Port $FrontendPort -BackendPortForProxy $BackendPort -Stamp $stamp
} catch {
    # No session has been saved; clean up the new backend too, avoiding unmanaged processes.
    try { taskkill /PID $backendProc.Id /T /F 2>&1 | Out-Null } catch { }
    Write-Fail "Frontend process creation failed: $($_.Exception.Message). The newly started backend was also stopped." 'Check Node and frontend\node_modules (repair with scripts\setup.ps1 -ForceFrontend if needed), then retry.'
}
Write-Host "    Frontend PID $($fe.Proc.Id); logs: $($fe.OutLog) / $($fe.ErrLog)"

Write-Step 'Wait for frontend readiness'
if (-not (Wait-HttpReady -Url "http://127.0.0.1:$FrontendPort/plan5/index.html" -TimeoutSeconds 90)) {
    # Stop all newly started processes but preserve logs.
    foreach ($procId in @($backendProc.Id, $fe.Proc.Id)) {
        try { taskkill /PID $procId /T /F 2>&1 | Out-Null } catch { }
    }
    Show-LogTail -LogFiles @($fe.ErrLog, $fe.OutLog)
    Write-Fail "Frontend did not become ready within 90 seconds (127.0.0.1:$FrontendPort). Both newly started services were stopped." "Full logs: $logDir"
}
Write-Ok "Frontend ready: http://127.0.0.1:$FrontendPort/plan5/"

# ---------- 7. Save session and open workbench ----------
try {
    $sessionPath = Save-StartSession -RepoRoot $repo -BackendPid $backendProc.Id -FrontendPid $fe.Proc.Id -Info @{
        backendPort = $BackendPort
        frontendPort = $FrontendPort
        adminPort = $AdminPort
        backendLog = $backendOutLog
        frontendLog = $fe.OutLog
        backendStartedAt = $backendStartedAt
        frontendStartedAt = $fe.StartedAt
    }
} catch {
    # If session writing fails, stop the new services to avoid unmanaged processes.
    foreach ($procId in @($backendProc.Id, $fe.Proc.Id)) {
        try { taskkill /PID $procId /T /F 2>&1 | Out-Null } catch { }
    }
    Write-Fail 'Failed to save startup session. Newly started services were stopped.' "Check write access to $(Get-RuntimeDir $repo), then retry."
}
Write-Ok "Startup session saved: $sessionPath"

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$FrontendPort/plan5/"
}
Write-Host ''
Write-Host 'Workbench URL: ' -NoNewline
Write-Host "http://127.0.0.1:$FrontendPort/plan5/" -ForegroundColor Green
Write-Host 'Stop with: scripts\stop.ps1'
Write-Host "Log directory: $logDir"
Write-Host 'First use: open Model connections to add an LLM service. You can browse the interface without one.'

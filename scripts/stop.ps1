# ResearchEva local workbench: service shutdown.
# Usage: scripts\stop.ps1 [-Force]
# Behavior:
#   - Read session.json and verify PID, start time, and command line before stopping a process.
#     Skip reused PIDs; never terminate unrelated processes.
#   - Stop backend and frontend process trees, including assessment subprocesses.
#   - Refuse to stop active assessments unless -Force is explicitly provided.
#     Forced shutdown interrupts tasks but retains existing artifacts and logs.
#   - Manually started services have no session record and are not stopped by this script.

param(
    [switch]$Force
)

. (Join-Path $PSScriptRoot 'common.ps1')

$repo = Get-RepoRoot
# Load data-directory settings consistently with start.ps1 (including local.env),
# so runtime\session.json can be located.
$null = Import-LocalEnvFile $repo
$session = Read-StartSession $repo

if (-not $session) {
    Write-Notice 'No startup session record (session.json) found.'
    Write-Host 'For manually started services (python -m uvicorn / npm run dev), press Ctrl+C in the owning terminal.' -ForegroundColor Cyan
    foreach ($p in @($script:BACKEND_PORT_DEFAULT, $script:ADMIN_PORT_DEFAULT, $script:FRONTEND_PORT_DEFAULT)) {
        if (Test-PortBusy -Port $p) {
            $owners = Get-ListeningPid -Port $p
            foreach ($opid in $owners) {
                $cmdline = Get-ProcessCommandLine -ProcessId $opid
                if ($cmdline -like "*$repo*") {
                    Write-Host "Possible project process PID $opid listens on port $p, but no session record can verify its identity; leaving it running." -ForegroundColor Yellow
                    Write-Host "If you confirm it should stop, run manually: taskkill /PID $opid /T" -ForegroundColor Yellow
                } else {
                    Write-Host "Port $p belongs to another application (PID $opid), unrelated to this workbench." -ForegroundColor Cyan
                }
            }
        }
    }
    exit 0
}

# ---------- Protect active tasks: require explicit -Force ----------
$backendAlive = Test-SessionProcessAlive -RepoRoot $repo -ProcessId ([int]$session.backendPid) -StartedAt $session.backendStartedAt -Pattern "*$repo*"
if ($backendAlive -and -not $Force) {
    # A failed task query does not mean there are no active tasks. Refuse shutdown
    # when status is unknown unless -Force is supplied.
    $activeCount = $null
    $queryError = ''
    foreach ($attempt in 1..2) {
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$([int]$session.backendPort)/api/evaluations" -TimeoutSec 5
            $items = @($resp.items)
            $activeCount = @($items | Where-Object { $_.status -in @('running', 'queued') }).Count
            break
        } catch {
            $queryError = $_.Exception.Message
            if ($attempt -lt 2) { Start-Sleep -Milliseconds 800 }
        }
    }
    if ($null -eq $activeCount) {
        Write-Fail "Cannot determine task status (backend is alive but query failed: $queryError). Leaving the backend running to protect possible assessments." 'To interrupt tasks while preserving artifacts/logs, run scripts\stop.ps1 -Force; otherwise retry scripts\stop.ps1 later.'
    }
    if ($activeCount -gt 0) {
        Write-Fail "$activeCount assessment task(s) are active. Leaving the backend running." 'To interrupt tasks while preserving artifacts/logs, run scripts\stop.ps1 -Force.'
    }
    Write-Host 'No active assessment tasks found.'
}

function Stop-SessionProcess {
    param(
        [string]$Name,
        [int]$ProcessId,
        [string]$StartedAt,
        [string]$Pattern
    )
    if ($ProcessId -le 0) { return }
    if (-not (Test-SessionProcessAlive -RepoRoot $repo -ProcessId $ProcessId -StartedAt $StartedAt -Pattern $Pattern)) {
        $cmdline = Get-ProcessCommandLine -ProcessId $ProcessId
        if ($cmdline) {
            Write-Notice "$Name PID $ProcessId has been reused by another application; skipping."
        } else {
            Write-Ok "$Name PID $ProcessId is no longer running."
        }
        return
    }
    Write-Host "Stopping $Name (PID $ProcessId and child processes)..."
    $null = taskkill /PID $ProcessId /T /F 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Ok "$Name stopped."
    } else {
        Write-Notice "Failed to stop $Name (taskkill exit code $LASTEXITCODE); check Task Manager."
    }
}

Stop-SessionProcess -Name 'Backend' -ProcessId ([int]$session.backendPid) -StartedAt $session.backendStartedAt -Pattern "*$repo*"
Stop-SessionProcess -Name 'Frontend' -ProcessId ([int]$session.frontendPid) -StartedAt $session.frontendStartedAt -Pattern "*$repo*"

# Verify ports have been released.
Start-Sleep -Milliseconds 800
foreach ($pair in @(@('Main API', [int]$session.backendPort), @('Model administration', [int]$session.adminPort), @('Frontend', [int]$session.frontendPort))) {
    if (Test-PortBusy -Port $pair[1]) {
        Write-Notice "$($pair[0]) port $($pair[1]) remains occupied, possibly by another application."
    } else {
        Write-Ok "$($pair[0]) port $($pair[1]) released."
    }
}

$sessionFile = Join-Path (Get-RuntimeDir $repo) 'session.json'
Remove-Item $sessionFile -Force -ErrorAction SilentlyContinue
Write-Host 'Workbench services stopped. Logs remain in the data directory logs subfolder.'

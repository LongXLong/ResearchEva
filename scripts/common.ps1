# ResearchEva local workbench: shared functions.
# Resolve the repository from each script's location; support spaces and Unicode paths.
# Default loopback ports: main API 8010, model administration 8011, frontend 5174.

$ErrorActionPreference = 'Stop'

# Decode captured native-command output as UTF-8 rather than the system code page.
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$script:BACKEND_PORT_DEFAULT = 8010
$script:ADMIN_PORT_DEFAULT = 8011
$script:FRONTEND_PORT_DEFAULT = 5174

function Get-RepoRoot {
    $root = Split-Path -Parent $PSScriptRoot
    $marker = Join-Path $root 'integration\research_eva\api.py'
    if (-not (Test-Path $marker)) {
        throw "Cannot find integration code in '$root' (missing integration\research_eva\api.py). Keep scripts under the repository root; do not copy this directory alone."
    }
    return (Resolve-Path $root).Path
}

function Get-VenvDir { param([string]$RepoRoot) Join-Path $RepoRoot '.venv' }

function Get-VenvPython { param([string]$RepoRoot) Join-Path (Get-VenvDir $RepoRoot) 'Scripts\python.exe' }

function Get-DataDir {
    # Match integration/research_eva/storage.py: default to integration\data.
    # Resolve relative RESEARCH_EVA_DATA paths against the repository, not the working directory.
    param([string]$RepoRoot)
    $envData = [System.Environment]::GetEnvironmentVariable('RESEARCH_EVA_DATA')
    if ($envData -and $envData.Trim()) {
        $value = $envData.Trim()
        if ([System.IO.Path]::IsPathRooted($value)) { return $value }
        return (Join-Path $RepoRoot $value)
    }
    return (Join-Path $RepoRoot 'integration\data')
}

function Get-LogDir { param([string]$RepoRoot) Join-Path (Get-DataDir $RepoRoot) 'logs' }

function Get-RuntimeDir { param([string]$RepoRoot) Join-Path (Get-DataDir $RepoRoot) 'runtime' }

function Test-PortBusy {
    param([int]$Port)
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
        $listener.Start()
        $listener.Stop()
        return $false
    } catch [System.Net.Sockets.SocketException] {
        return $true
    }
}

function Get-ListeningPid {
    # Return process IDs listening on the port, including unrelated processes.
    param([int]$Port)
    $pids = @()
    try {
        $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        foreach ($c in $conns) { $pids += $c.OwningProcess }
    } catch { }
    return @($pids | Select-Object -Unique)
}

function Get-ProcessCreationTime {
    param([int]$ProcessId)
    try {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction Stop
        if ($proc) { return (Get-Date $proc.CreationDate) }
    } catch { }
    return $null
}

function Get-ProcessCommandLine {
    param([int]$ProcessId)
    try {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction Stop
        if ($proc) { return [string]$proc.CommandLine }
    } catch { }
    return ''
}

function Save-StartSession {
    # Record process identity; stopping requires identity verification, not only a PID.
    param(
        [string]$RepoRoot,
        [int]$BackendPid,
        [int]$FrontendPid,
        [hashtable]$Info
    )
    $dir = Get-RuntimeDir $RepoRoot
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $session = [ordered]@{
        backendPid = $BackendPid
        frontendPid = $FrontendPid
        startedAt = (Get-Date -Format 'o')
        backendPort = $Info.backendPort
        frontendPort = $Info.frontendPort
        adminPort = $Info.adminPort
        backendLog = $Info.backendLog
        frontendLog = $Info.frontendLog
        backendStartedAt = $Info.backendStartedAt
        frontendStartedAt = $Info.frontendStartedAt
    }
    $path = Join-Path $dir 'session.json'
    $session | ConvertTo-Json | Set-Content -Path $path -Encoding UTF8
    return $path
}

function Read-StartSession {
    param([string]$RepoRoot)
    $path = Join-Path (Get-RuntimeDir $RepoRoot) 'session.json'
    if (-not (Test-Path $path)) { return $null }
    try {
        return Get-Content $path -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

function Test-SessionProcessAlive {
    # Require a live PID, matching start time, and a command line pointing to this repository.
    param(
        [string]$RepoRoot,
        [int]$ProcessId,
        [string]$StartedAt,
        [string]$Pattern   # Required command-line fragment (-like wildcard pattern).
    )
    if ($ProcessId -le 0) { return $false }
    $cmdline = Get-ProcessCommandLine -ProcessId $ProcessId
    if (-not $cmdline) { return $false }
    if ($cmdline -notlike $Pattern) { return $false }
    if ($StartedAt) {
        $birth = Get-ProcessCreationTime -ProcessId $ProcessId
        if (-not $birth) { return $false }
        try {
            $recorded = [datetime]::Parse($StartedAt, [System.Globalization.CultureInfo]::InvariantCulture)
        } catch { return $false }
        if ([System.Math]::Abs(($birth - $recorded.ToLocalTime()).TotalSeconds) -gt 5) { return $false }
    }
    return $true
}

function Import-LocalEnvFile {
    # Load integration\local.env (KEY=VALUE); existing process variables take precedence.
    # Accept UTF-8 with or without a BOM. Set variables without printing their values.
    # Keep these rules consistent with research_eva/__init__.py.
    param([string]$RepoRoot)
    $path = Join-Path $RepoRoot 'integration\local.env'
    $applied = @()
    if (-not (Test-Path $path)) { return $applied }
    # PowerShell 5.1 -Encoding UTF8 supports both BOM and BOM-less UTF-8 files.
    foreach ($line in (Get-Content $path -Encoding UTF8)) {
        $text = $line.Trim()
        if (-not $text -or $text.StartsWith('#')) { continue }
        $idx = $text.IndexOf('=')
        if ($idx -lt 1) { continue }
        $key = $text.Substring(0, $idx).Trim()
        $value = $text.Substring($idx + 1).Trim()
        if ($value.Length -ge 2 -and (
                ($value.StartsWith('"') -and $value.EndsWith('"')) -or
                ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        if (-not $key -or $key -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { continue }
        $existing = [System.Environment]::GetEnvironmentVariable($key)
        if (-not $existing) {
            Set-Item -Path "Env:$key" -Value $value
            $applied += $key
        }
    }
    return $applied
}

function Wait-HttpReady {
    # Poll HTTP readiness; return $true/$false without raising an exception.
    param([string]$Url, [int]$TimeoutSeconds)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) { return $true }
        } catch { }
        Start-Sleep -Milliseconds 800
    }
    return $false
}

function Write-Step { param([string]$Message) Write-Host "==> $Message" }

function Write-Ok { param([string]$Message) Write-Host "[PASS] $Message" -ForegroundColor Green }

function Write-Notice { param([string]$Message) Write-Host "[NOTICE] $Message" -ForegroundColor Yellow }

function Write-Fail {
    param([string]$Message, [string]$Hint = '')
    Write-Host "[FAIL] $Message" -ForegroundColor Red
    if ($Hint) { Write-Host "Next step: $Hint" -ForegroundColor Yellow }
    exit 1
}

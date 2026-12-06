# ResearchEva local workbench: Windows installer; manual installation is documented in README.
# Usage in PowerShell: scripts\setup.ps1
#   Optional arguments:
#     -Python <python.exe path>   Interpreter used to create the virtual environment.
#     -ForceFrontend             Ignore markers and reinstall missing/damaged frontend dependencies.
# Behavior:
#   - Create .venv under the repository without modifying global Python.
#   - Install three assessment modules and integration in editable mode.
#   - Install locked frontend dependencies with npm ci.
#   - Allow reruns without deleting tasks, keys, or assessment results.
#   - Do not modify execution policy or install system software; no administrator rights required.

param(
    [string]$Python = '',
    [switch]$ForceFrontend
)

. (Join-Path $PSScriptRoot 'common.ps1')

$repo = Get-RepoRoot
$venvDir = Get-VenvDir $repo
$venvPython = Get-VenvPython $repo

Write-Host "ResearchEva local workbench installation"
Write-Host "Repository: $repo"

# ---------- 1. Select Python ----------
Write-Step 'Check Python'

# Prior installation checks covered 3.12 and 3.14; 3.10/3.11/3.13 are declared but not individually tested.
$supported = @(
    @{ Major = 3; Minor = 12; Verified = $true },
    @{ Major = 3; Minor = 14; Verified = $true },
    @{ Major = 3; Minor = 11; Verified = $false },
    @{ Major = 3; Minor = 13; Verified = $false },
    @{ Major = 3; Minor = 10; Verified = $false }
)

function Get-PythonCandidateInfo {
    param([string[]]$CommandPrefix)
    try {
        $exe = $CommandPrefix[0]
        $rest = @()
        if ($CommandPrefix.Count -gt 1) { $rest = $CommandPrefix[1..($CommandPrefix.Count - 1)] }
        $out = & $exe @rest -c "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        return ([string]$out).Trim()
    } catch { return $null }
}

$chosen = $null          # @{ Prefix = @(); Version = '3.12'; Verified = $bool }
if ($Python) {
    if (-not (Test-Path $Python)) {
        Write-Fail "Python executable not found: $Python" 'Check the python.exe path supplied with -Python.'
    }
    $v = Get-PythonCandidateInfo @($Python)
    if (-not $v) { Write-Fail "Cannot run Python: $Python" 'Confirm that this file is a usable Python interpreter.' }
    $chosen = @{ Prefix = @($Python); Version = $v; Verified = ($v -eq '3.12') }
} else {
    foreach ($cand in $supported) {
        $v = Get-PythonCandidateInfo @('py', "-$($cand.Major).$($cand.Minor)")
        if ($v -eq "$($cand.Major).$($cand.Minor)") {
            $chosen = @{ Prefix = @('py', "-$($cand.Major).$($cand.Minor)"); Version = $v; Verified = $cand.Verified }
            break
        }
    }
    if (-not $chosen) {
        $v = Get-PythonCandidateInfo @('python')
        if ($v) {
            $major = [int]($v.Split('.')[0]); $minor = [int]($v.Split('.')[1])
            if ($major -eq 3 -and $minor -ge 10 -and $minor -le 14) {
                $verified = ($v -eq '3.12' -or $v -eq '3.14')
                $chosen = @{ Prefix = @('python'); Version = $v; Verified = $verified }
            }
        }
    }
}

if (-not $chosen) {
    Write-Fail 'Supported Python not found (3.10-3.14 required; 3.12 recommended).' 'Install Python 3.12 from https://www.python.org/downloads/ with Add to PATH, or install the py launcher, then rerun.'
}
$verifiedNote = if ($chosen.Verified) { '(previous installation checks covered this version)' } else { '(not individually tested; declared supported by dependencies; use Python 3.12 if installation fails)' }
Write-Ok "Using Python $($chosen.Version) $verifiedNote"

# ---------- 2. Check Node.js and npm ----------
Write-Step 'Check Node.js and npm'
$nodeOk = $true
try {
    $nodeVersion = ([string](& node --version)).Trim()
    $npmVersion = ([string](& npm --version)).Trim()
} catch {
    $nodeOk = $false
}
if (-not $nodeOk) {
    Write-Fail 'Node.js or npm not found.' 'Install Node.js 22 LTS from https://nodejs.org/ (22.23 previously tested), then reopen PowerShell.'
}
$nodeMajor = [int]($nodeVersion.TrimStart('v').Split('.')[0])
$nodeMinor = [int]($nodeVersion.TrimStart('v').Split('.')[1])
$nodeSatisfiesVite = (($nodeMajor -eq 20 -and $nodeMinor -ge 19) -or ($nodeMajor -gt 22) -or ($nodeMajor -eq 22 -and $nodeMinor -ge 12))
if (-not $nodeSatisfiesVite) {
    Write-Fail "Node.js $nodeVersion does not meet frontend requirements (^20.19.0 or >=22.12.0)." 'Install Node.js 22 LTS and retry.'
}
$nodeVerifiedNote = if ($nodeMajor -eq 22) { '(22.x previously tested)' } else { '(20.19+ not individually tested; meets declared Vite 8 requirements)' }
Write-Ok "Node.js $nodeVersion / npm $npmVersion $nodeVerifiedNote"

# ---------- 3. Create or reuse the virtual environment ----------
Write-Step 'Create project virtual environment .venv'
if (Test-Path $venvPython) {
    Write-Ok '.venv already exists; reuse it without deleting its contents.'
} else {
    $venvExe = $chosen.Prefix[0]
    $venvRest = @()
    if ($chosen.Prefix.Count -gt 1) { $venvRest = $chosen.Prefix[1..($chosen.Prefix.Count - 1)] }
    & $venvExe @venvRest -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        Write-Fail 'Failed to create the virtual environment.' 'Check write access and path control characters, or retry with another -Python interpreter.'
    }
    Write-Ok "Virtual environment created: $venvDir"
}

# ---------- 4. Install backend dependencies ----------
Write-Step 'Install backend dependencies (editable fidelity / validity / novelty / integration)'
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Notice 'pip upgrade failed (possibly offline). Attempting installation with the existing pip.'
}
& $venvPython -m pip install -e "$repo\fidelity" -e "$repo\validity" -e "$repo\novelty" -e "$repo\integration"
if ($LASTEXITCODE -ne 0) {
    Write-Fail 'Backend dependency installation failed.' 'Review the final pip messages for network or Python-version compatibility errors. Fix the cause and rerun to resume.'
}
Write-Ok 'Backend dependencies installed.'

# ---------- 5. Verify module entry points ----------
Write-Step 'Verify module command-line entry points'
$scriptsDir = Join-Path $venvDir 'Scripts'
$missingEntries = @()
foreach ($entry in @('fidelity-eva.exe', 'effectiveness-eva.exe', 'novelty-eva.exe')) {
    if (-not (Test-Path (Join-Path $scriptsDir $entry))) { $missingEntries += $entry }
}
if ($missingEntries.Count -gt 0) {
    Write-Fail "Missing module entry points: $($missingEntries -join ', ')." 'Rerun this script; if the issue persists, run scripts\doctor.ps1 for diagnostics.'
}
Write-Ok 'fidelity-eva / effectiveness-eva / novelty-eva are installed in the project virtual environment.'

# ---------- 6. Install locked frontend dependencies ----------
Write-Step 'Install frontend dependencies (npm ci using package-lock.json)'
$frontend = Join-Path $repo 'frontend'
$lockPath = Join-Path $frontend 'package-lock.json'
$pkgJsonPath = Join-Path $frontend 'package.json'
# Compare content hashes of package-lock.json and package.json with the marker
# node_modules\.research-eva-sync, written after successful npm ci. It records configuration,
# not dependency integrity; use -ForceFrontend to repair missing or damaged dependencies.
$stampPath = Join-Path $frontend 'node_modules\.research-eva-sync'
$lockStamp = '{0}|{1}' -f (Get-FileHash $lockPath -Algorithm SHA256).Hash, (Get-FileHash $pkgJsonPath -Algorithm SHA256).Hash
$needInstall = $true
if (-not $ForceFrontend) {
    if (Test-Path $stampPath) {
        $stamp = (Get-Content $stampPath -Raw -ErrorAction SilentlyContinue)
        if ("$stamp".Trim() -eq $lockStamp) {
            $needInstall = $false
            Write-Ok 'Frontend installation marker matches package-lock.json / package.json; skipping reinstall. Use -ForceFrontend to repair damaged dependencies.'
        }
    }
} else {
    Write-Host '-ForceFrontend specified: ignore the marker and reinstall frontend dependencies.'
}
if ($needInstall) {
    # npm ci rebuilds node_modules; a running frontend can lock native modules on Windows.
    # Attempt exclusive access to this project's native modules; block only when actually locked.
    # Vite processes in unrelated projects do not block this installation.
    $lockProbe = Join-Path $frontend 'node_modules\@rolldown\binding-win32-x64-msvc\rolldown-binding.win32-x64-msvc.node'
    $lockedByUs = $false
    if (Test-Path $lockProbe) {
        try {
            $stream = [System.IO.File]::Open($lockProbe, 'Open', 'ReadWrite', 'None')
            $stream.Close()
        } catch {
            $lockedByUs = $true
        }
    }
    if ($lockedByUs) {
        $runningVite = @()
        try {
            $procs = Get-CimInstance Win32_Process -Filter "Name='node.exe'" -ErrorAction SilentlyContinue
            foreach ($proc in $procs) {
                if (-not $proc.CommandLine) { continue }
                if ($proc.CommandLine -like "*$frontend*" -or
                    $proc.CommandLine -like "*node_modules/vite/bin/vite.js*" -or
                    $proc.CommandLine -like "*node_modules\vite\bin\vite.js*") { $runningVite += $proc.ProcessId }
            }
        } catch { }
        $ownerHint = if ($runningVite.Count -gt 0) { "Possible owners (Node PIDs: $($runningVite -join ', '))." } else { 'No obvious Vite process found; antivirus or another tool may hold the files.' }
        Write-Fail "Frontend dependencies are in use (native modules in node_modules are locked). $ownerHint" 'Run scripts\stop.ps1 or close the owning terminal, then rerun.'
    }
    Push-Location $frontend
    try {
        & npm ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) {
            Write-Fail 'Frontend dependency installation failed.' 'Review npm output above; check network access and rerun.'
        }
    } finally {
        Pop-Location
    }
    # npm ci rebuilt node_modules; recompute hashes and write the installation marker.
    $lockStamp = '{0}|{1}' -f (Get-FileHash $lockPath -Algorithm SHA256).Hash, (Get-FileHash $pkgJsonPath -Algorithm SHA256).Hash
    Set-Content -Path $stampPath -Value $lockStamp -Encoding ASCII
    Write-Ok 'Frontend dependencies installed.'
}

# ---------- 7. Data directory ----------
$dataDir = Get-DataDir $repo
New-Item -ItemType Directory -Force -Path (Get-LogDir $repo) | Out-Null
Write-Ok "Data directory: $dataDir (tasks, credentials, and logs; installation does not clear it)"

Write-Host ''
Write-Host 'Installation complete. Recommended next steps:'
Write-Host '  scripts\doctor.ps1   Check environment and dependency readiness'
Write-Host '  scripts\start.ps1    Start the local workbench and open the browser'
Write-Host 'Model keys are not required for startup. Add an LLM connection on the Model connections page.'

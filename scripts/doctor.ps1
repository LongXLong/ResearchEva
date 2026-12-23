# ResearchEva local workbench: installation and runtime diagnostics.
# Usage: scripts\doctor.ps1
#   Optional arguments:
#     -BackendPort / -AdminPort / -FrontendPort   Match the nondefault start.ps1 ports.
#     -Online   Explicitly enable external connectivity checks (off by default; no paid LLM calls).
# Levels: BLOCKED = cannot run; CONFIGURE = setup needed; NOTE = optional; UNSUPPORTED = unavailable.
# Never print real keys. Check LLM configuration presence without inference requests.

param(
    [int]$BackendPort = 0,
    [int]$AdminPort = 0,
    [int]$FrontendPort = 0,
    [switch]$Online
)

. (Join-Path $PSScriptRoot 'common.ps1')

$repo = Get-RepoRoot
# Load integration\local.env as start/stop do, ensuring consistent data-directory resolution.
$null = Import-LocalEnvFile $repo
if ($BackendPort -le 0) { $BackendPort = $script:BACKEND_PORT_DEFAULT }
if ($AdminPort -le 0) { $AdminPort = $script:ADMIN_PORT_DEFAULT }
if ($FrontendPort -le 0) { $FrontendPort = $script:FRONTEND_PORT_DEFAULT }
$venvPython = Get-VenvPython $repo
$dataDir = Get-DataDir $repo
$logDir = Get-LogDir $repo

$blockers = New-Object System.Collections.Generic.List[string]
$todo = New-Object System.Collections.Generic.List[string]
$notes = New-Object System.Collections.Generic.List[string]
$unsupported = New-Object System.Collections.Generic.List[string]

function Invoke-DoctorCheck {
    param([string]$Check, [string]$DataDir = '')
    $args2 = @($venvPython, (Join-Path $PSScriptRoot 'doctor_checks.py'), '--repo', $repo, '--check', $Check)
    if ($DataDir) { $args2 += @('--data-dir', $DataDir) }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $args2[0] $args2[1..($args2.Count - 1)] 2>$null
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($LASTEXITCODE -ge 2) { return $null }
    try { return ($out -join "`n") | ConvertFrom-Json } catch { return $null }
}

Write-Host "ResearchEva environment checks"
Write-Host "Repository: $repo"
Write-Host ''

# ---------- 1. Basic tools ----------
Write-Step 'Python / Node.js / npm'
$pythonFound = $false
if (Test-Path $venvPython) {
    $pyVer = & $venvPython -c "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
    if ($LASTEXITCODE -eq 0) {
        $pythonFound = $true
        Write-Ok "Project virtual environment: Python $pyVer ($venvPython)"
    }
}
if (-not $pythonFound) {
    $blockers.Add('Project virtual environment missing (.venv\Scripts\python.exe). Run scripts\setup.ps1 first.')
    Write-Host "[BLOCKED] Project virtual environment missing" -ForegroundColor Red
}

$nodeOk = $true
try {
    $nodeVersion = ([string](& node --version)).Trim()
    $npmVersion = ([string](& npm --version)).Trim()
} catch { $nodeOk = $false }
if (-not $nodeOk) {
    $blockers.Add('Node.js / npm not found. Install Node.js 22 LTS and reopen PowerShell.')
    Write-Host "[BLOCKED] Node.js / npm not found" -ForegroundColor Red
} else {
    $nodeMajor = [int]($nodeVersion.TrimStart('v').Split('.')[0]); $nodeMinor = [int]($nodeVersion.TrimStart('v').Split('.')[1])
    # Match setup.ps1 and README: ^20.19.0 || >=22.12.0 (Vite 8 requirement).
    if (($nodeMajor -eq 20 -and $nodeMinor -ge 19) -or ($nodeMajor -gt 22) -or ($nodeMajor -eq 22 -and $nodeMinor -ge 12)) {
        Write-Ok "Node.js $nodeVersion / npm $npmVersion"
    } else {
        $blockers.Add("Node.js $nodeVersion is too old; the frontend requires ^20.19.0 or >=22.12.0. Upgrade to Node.js 22 LTS.")
        Write-Host "[BLOCKED] Unsupported Node.js version: $nodeVersion" -ForegroundColor Red
    }
}

# ---------- 2. Module imports and entry points ----------
if ($pythonFound) {
    Write-Step 'Assessment module imports and command-line entry points'
    $env:PATH = (Split-Path $venvPython) + [System.IO.Path]::PathSeparator + $env:PATH
    $entry = Invoke-DoctorCheck -Check 'entry'
    if ($null -eq $entry) {
        $blockers.Add('Module import check failed (doctor_checks.py). Rerun scripts\setup.ps1.')
    } else {
        foreach ($p in $entry.modules.PSObject.Properties) {
            $m = $p.Value
            if (-not $m.ok) { $blockers.Add("Module $($p.Name) failed to import: $($m.error)") }
            elseif (-not $m.in_repo) { $blockers.Add("Module $($p.Name) points outside this repository ($($m.path)); another copy may be installed. Recreate .venv using scripts\setup.ps1.") }
        }
        if ($entry.ok) { Write-Ok 'research_eva / fidelity_eva / effectiveness_eva / novelty_eva import successfully from this repository' }
        $badEntries = @()
        foreach ($e in $entry.entries.PSObject.Properties) {
            $v = $e.Value
            if (-not $v.in_this_venv) { $badEntries += "$($e.Name) -> $($v.found_path)" }
        }
        if ($badEntries.Count -gt 0) {
            $blockers.Add("Module entry points do not use this virtual environment: $($badEntries -join '; '). Run scripts\setup.ps1; do not rely on entry points from other environments.")
        } else {
            Write-Ok 'fidelity-eva / effectiveness-eva / novelty-eva entry points use this project .venv'
        }
    }

    Write-Step 'PDF parsing components'
    $pdf = Invoke-DoctorCheck -Check 'pdf'
    if ($null -eq $pdf) {
        $blockers.Add('PDF parsing check failed to run.')
    } elseif ($pdf.ok) {
        if ($pdf.pymupdf4llm) { Write-Ok 'PyMuPDF parsing, pymupdf4llm, and synthetic PDF round trip passed' } else { $blockers.Add('pymupdf4llm is unavailable (required for Code Fidelity paper parsing). Run scripts\setup.ps1.') }
    } else {
        $blockers.Add("PDF parsing component error: $($pdf.error)")
    }

    Write-Step 'Code Fidelity parser (tree-sitter with synthetic code)'
    $parser = Invoke-DoctorCheck -Check 'parser'
    if ($null -eq $parser) {
        $blockers.Add('tree-sitter check failed to run.')
    } elseif ($parser.ok) {
        Write-Ok 'tree-sitter and its language package parsed the synthetic Python code'
    } else {
        $blockers.Add("Code parser error: $($parser.error). Code Fidelity requires the tree-sitter language package. Run scripts\setup.ps1.")
    }

    Write-Step 'Credential encryption/decryption (temporary data; no real keys read)'
    $tmpCrypto = Join-Path ([System.IO.Path]::GetTempPath()) ("research-eva-doctor-" + [System.Guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $tmpCrypto | Out-Null
    $crypto = Invoke-DoctorCheck -Check 'crypto' -DataDir $tmpCrypto
    if ($null -eq $crypto) {
        $blockers.Add('Credential encryption check failed to run.')
    } elseif ($crypto.ok) {
        $cipherName = if ($crypto.cipher -eq 'dpapi') { 'Windows DPAPI (bound to the current user)' } else { 'cryptography/Fernet (key file in the data directory)' }
        Write-Ok "Credential encryption/decryption round trip passed ($cipherName)"
    } else {
        $blockers.Add("Credential encryption error: $($crypto.error). The workbench will refuse to save model keys on this machine.")
    }
    $tmpRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\')
    $resolvedCrypto = (Resolve-Path -LiteralPath $tmpCrypto).Path
    if ((Split-Path -Parent $resolvedCrypto) -eq $tmpRoot -and
        (Split-Path -Leaf $resolvedCrypto) -match '^research-eva-doctor-[a-f0-9]{8}$') {
        Remove-Item -Recurse -Force -LiteralPath $resolvedCrypto -ErrorAction SilentlyContinue
    }

    Write-Step 'Model configuration status (read only; no requests)'
    $llm = Invoke-DoctorCheck -Check 'llm' -DataDir $dataDir
    $allConfigured = $true
    if ($null -ne $llm -and $llm.ok) {
        if ($llm.memory_errors) { $blockers.Add("Vector memory: $($llm.memory_errors -join ', ')") }
        else { Write-Ok 'Idea Effectiveness vector memory is readable.' }
    }
    if ($null -eq $llm -or -not $llm.ok) {
        $blockers.Add('Could not check the module configuration or load the vector memory. Check the installation and run setup again.')
    } else {
        foreach ($p in $llm.profiles.PSObject.Properties) {
            if (-not $p.Value.configured) {
                $allConfigured = $false
                $todo.Add("Model configuration [$($p.Name)] is incomplete: $($p.Value.missing -join '; '). Add an LLM connection on the Model connections page after startup.")
            }
        }
        if ($allConfigured) {
            Write-Ok 'All module/mode configurations exist. This confirms configuration presence, not service availability; actual calls determine connectivity.'
        } else {
            Write-Notice 'Some model settings are missing. The workbench can still start; configure them on the Model connections page.'
        }
    }
}

# ---------- 3. Data and log directories ----------
Write-Step 'Data and log directories'
try {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $probe = Join-Path $logDir ('.doctor-write-probe-' + [System.Guid]::NewGuid().ToString('N').Substring(0, 8))
    Set-Content -Path $probe -Value 'probe'
    Remove-Item $probe -Force
    Write-Ok "Data directory $dataDir and log directory $logDir are writable"
} catch {
    $blockers.Add("Data or log directory is not writable: $($_.Exception.Message). Check filesystem permissions for $dataDir.")
}

# ---------- 4. Ports and service addresses ----------
Write-Step "Port availability (backend $BackendPort / administration $AdminPort / frontend $FrontendPort)"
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
            if ($cmdline -like "*$repo*") { $desc += "PID $opid (this project) " }
            elseif ($cmdline -like '*research_eva.api:app*') { $desc += "PID $opid (project backend started elsewhere; stop it from that environment) " }
            else { $desc += "PID $opid (another application) " }
        }
        $blockers.Add("$($p.Name) port $($p.Port) is occupied: $desc. For a project session, use scripts\stop.ps1; otherwise stop the owning application or explicitly select different -BackendPort/-AdminPort/-FrontendPort values.")
    } else {
        Write-Ok "$($p.Name) port $($p.Port) is available"
    }
}

# ---------- 5. Frontend dependencies ----------
Write-Step 'Frontend dependencies'
$vitePkg = Join-Path $repo 'frontend\node_modules\vite\package.json'
if (Test-Path $vitePkg) {
    # Read versions with Node to avoid PowerShell 5.1 JSON-property compatibility issues.
    $cmp = (& node -e "try{const l=require(process.argv[1]);const v=require(process.argv[2]);const lv=l.packages&&l.packages['node_modules/vite']&&l.packages['node_modules/vite'].version;console.log(lv===v.version?'match':'mismatch '+lv+' vs '+v.version)}catch(e){console.log('error')}" -- (Join-Path $repo 'frontend\package-lock.json') $vitePkg)
    if ("$cmp" -eq 'match') { Write-Ok 'Frontend dependencies exist and the installation marker matches package-lock.json / package.json. Individual files are not verified; use scripts\setup.ps1 -ForceFrontend to repair missing or damaged dependencies.' }
    else { $notes.Add("Frontend installation marker does not match package-lock.json / package.json ($cmp). Run scripts\setup.ps1 to synchronize, or scripts\setup.ps1 -ForceFrontend to repair dependencies.") }
} else {
    $blockers.Add('Frontend dependencies are missing (frontend\node_modules). Run scripts\setup.ps1.')
}

# ---------- 6. Capability limits ----------
$unsupported.Add('Idea Effectiveness plans experiments and checks reported evidence. It does not execute experiments.')
$unsupported.Add('The integrated landscape builder does not yet pass --unpaywall-email to the module.')

# ---------- 7. External connectivity (only with -Online) ----------
if ($Online) {
    Write-Step 'External connectivity (explicitly enabled)'
    foreach ($target in @('https://api.openalex.org', 'https://api.semanticscholar.org', 'https://arxiv.org')) {
        try {
            $resp = Invoke-WebRequest -Uri $target -UseBasicParsing -TimeoutSec 8 -Method Head
            Write-Ok "$target is reachable (HTTP $($resp.StatusCode))"
        } catch {
            $code = $null
            try { $code = [int]$_.Exception.Response.StatusCode } catch { }
            if ($code -eq 401) { $notes.Add("$target returned 401: authentication failed (missing or invalid credentials).") }
            elseif ($code -eq 429) { $notes.Add("$target returned 429: rate limited. Literature retrieval may be affected.") }
            else { $notes.Add("$target is unreachable (network failure or firewall). This affects new-landscape retrieval, not other features.") }
        }
    }
} else {
    $notes.Add('External connectivity was not checked (off by default; use scripts\doctor.ps1 -Online). OpenAlex / Semantic Scholar / arXiv credentials are optional for retrieval.')
}

# ---------- Summary ----------
Write-Host ''
Write-Host '========== Check results =========='
if ($blockers.Count -gt 0) {
    foreach ($b in $blockers) { Write-Host "[BLOCKED] $b" -ForegroundColor Red }
}
if ($todo.Count -gt 0) {
    foreach ($t in $todo) { Write-Host "[CONFIGURE] $t" -ForegroundColor Yellow }
}
if ($notes.Count -gt 0) {
    foreach ($n in $notes) { Write-Host "[NOTE] $n" -ForegroundColor Cyan }
}
if ($unsupported.Count -gt 0) {
    foreach ($u in $unsupported) { Write-Host "[UNSUPPORTED] $u" -ForegroundColor Magenta }
}
Write-Host ''
if ($blockers.Count -gt 0) {
    Write-Host "$($blockers.Count) blocking issue(s). Address the messages above and rerun this script." -ForegroundColor Red
    exit 1
}
Write-Host 'No blocking issues. CONFIGURE and NOTE messages do not prevent workbench startup.'
Write-Host 'Next step: scripts\start.ps1'
exit 0

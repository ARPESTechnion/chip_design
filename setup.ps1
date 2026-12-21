<#
.SYNOPSIS
    Sets up the Python virtual environment for this repo (automates the
    "Setup" section of README.md).

.DESCRIPTION
    Creates .\venv (unless it already exists) and installs requirements.txt
    into it -- everything needed for the full pipeline (flake_detection,
    grid_preperation, channels_model) lives in that one file, EXCEPT
    matlabengine (see below).

    matlabengine is version-locked to a specific MATLAB release (e.g.
    matlabengine 26.1 only works against a local MATLAB R2026a install --
    MathWorks publishes a distinct matlabengine version per release, not one
    version that works everywhere) -- pip installing whatever's hardcoded in
    requirements.txt silently gives you a matlabengine that can't find/talk
    to a differently-versioned local MATLAB. So this script detects your
    actual installed MATLAB release (scanning Program Files\MATLAB\R*) and
    installs the matlabengine version that matches it instead of
    requirements.txt's own pin -- see Get-MatlabEngineVersion below for the
    release-string -> pip-version mapping this relies on.

    Cannot install MATLAB itself (it's licensed commercial software -- no
    script can do that) or verify the Image Processing Toolbox is actually
    LICENSED under it (only that its files are present on disk, a
    best-effort proxy -- real confirmation only happens when grid_preperation
    actually calls rgb2ind). Also does NOT touch: the trained
    channels_model.onnx download, or grid_preperation\BaseGrid.cif -- see
    README.md's own Setup section for those.

    Python: the pinned packages need exactly Python 3.13 (64-bit) -- torch
    2.6.0+cu124 and matlabengine for R2026a have no wheels/support past 3.13,
    numpy 2.5.1 needs 3.12+. This script finds a Python 3.13 (py launcher,
    PATH, or the default per-user install folder), installs it with winget
    if there is none, and builds the venv from it -- never from whatever
    other `python` happens to be first on PATH. An existing venv made with a
    different Python version is deleted and rebuilt.

.PARAMETER Force
    Delete and recreate an existing .\venv instead of reusing it.

.PARAMETER VenvPath
    Where to create the venv (default: .\venv in the repo).

.EXAMPLE
    .\setup.ps1
.EXAMPLE
    .\setup.ps1 -Force
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [string]$VenvPath
)

$RequiredPython = '3.13'

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

function Get-PythonVersion {
    # "3.13" for the given interpreter path, or $null if it doesn't run.
    param([Parameter(Mandatory)][string]$Exe)
    # Local 'Continue': under the script's 'Stop', Windows PowerShell 5.1 turns
    # a native program's (redirected) stderr into a terminating error -- e.g.
    # the Store's python.exe stub when no Python is installed.
    $ErrorActionPreference = 'Continue'
    try {
        $v = & $Exe -c "import sys, struct; print(sys.version_info[0], sys.version_info[1], struct.calcsize('P') * 8)" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $v) { return $null }
        $major, $minor, $bits = ($v | Select-Object -First 1).Trim() -split '\s+'
        if ($bits -ne '64') { return $null }      # 32-bit Python: no torch wheels
        return "$major.$minor"
    } catch { return $null }
}

function Find-RequiredPython {
    # Full path of a 64-bit Python $RequiredPython, or $null.
    $ErrorActionPreference = 'Continue'   # see Get-PythonVersion: `py -3.13` writes to stderr when 3.13 is missing
    $candidates = @()
    $pyLaunchers = @((Get-Command py -ErrorAction SilentlyContinue).Source,
                     (Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher\py.exe')) | Where-Object { $_ -and (Test-Path $_) }
    foreach ($py in $pyLaunchers) {          # (a launcher winget just installed isn't on this session's PATH yet)
        try {
            $exe = & $py "-$RequiredPython" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { $candidates += ($exe | Select-Object -First 1).Trim() }
        } catch { }
    }
    foreach ($name in @("python$RequiredPython", 'python')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { $candidates += $cmd.Source }
    }
    $short = $RequiredPython -replace '\.', ''
    $candidates += Join-Path $env:LOCALAPPDATA "Programs\Python\Python$short\python.exe"
    $candidates += Join-Path ${env:ProgramFiles} "Python$short\python.exe"
    foreach ($exe in $candidates) {
        if ($exe -and (Test-Path $exe) -and (Get-PythonVersion -Exe $exe) -eq $RequiredPython) { return $exe }
    }
    return $null
}

function Get-RequiredPython {
    # A Python $RequiredPython to build the venv from -- installed with winget
    # (per-user, no admin) if there is none yet.
    $exe = Find-RequiredPython
    if ($exe) { return $exe }
    Write-Host "Python $RequiredPython (64-bit) not found -- installing it with winget..." -ForegroundColor Yellow
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "Python $RequiredPython is required and winget is not available to install it. Install Python $RequiredPython (64-bit) from https://www.python.org/downloads/windows/ and re-run."
    }
    & winget install --id "Python.Python.$RequiredPython" --exact --scope user --silent `
        --accept-package-agreements --accept-source-agreements
    $exe = Find-RequiredPython
    if (-not $exe) {
        throw "winget finished but Python $RequiredPython still wasn't found. Install it from https://www.python.org/downloads/windows/ (64-bit), open a new terminal and re-run."
    }
    return $exe
}

function Get-VenvPythonVersion {
    # The Python version an existing venv was made with (from pyvenv.cfg), or $null.
    param([Parameter(Mandatory)][string]$Path)
    $cfg = Join-Path $Path 'pyvenv.cfg'
    if (-not (Test-Path $cfg)) { return $null }
    $line = Get-Content $cfg | Where-Object { $_ -match '^\s*(version|version_info)\s*=' } | Select-Object -First 1
    if ($line -match '=\s*(\d+)\.(\d+)') { return "$($Matches[1]).$($Matches[2])" }
    return $null
}

function Find-MatlabInstalls {
    <#
    Every local MATLAB install found under the default Windows install
    location (Program Files\MATLAB\R20XXx), newest release first. A custom
    install location isn't scanned -- if you installed MATLAB somewhere
    else, install matlabengine by hand instead (see the version-mapping
    note printed at the end of this script).
    #>
    $root = Join-Path ${env:ProgramFiles} 'MATLAB'
    if (-not (Test-Path $root)) { return @() }
    Get-ChildItem -Path $root -Directory -Filter 'R20*' -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'bin\matlab.exe') } |
        ForEach-Object {
            [PSCustomObject]@{
                Release          = $_.Name
                Root             = $_.FullName
                HasImageToolbox  = Test-Path (Join-Path $_.FullName 'toolbox\images')
            }
        } |
        Sort-Object Release -Descending
}

function Get-MatlabEngineVersion {
    <#
    MathWorks' matlabengine pip package is versioned "<2-digit release
    year>.<1 for an 'a' release, 2 for a 'b' release>.<update>" -- e.g.
    R2026a -> 26.1.x, R2024b -> 24.2.x. Returns the "YY.N" prefix (installed
    as matlabengine==YY.N.*: PyPI has only the update versions, e.g. 26.1.1
    and 26.1.12, so an exact "==26.1" matches nothing), or $null if `Release`
    isn't in the expected "R20YY[ab]" shape.
    #>
    param([Parameter(Mandatory)][string]$Release)
    if ($Release -notmatch '^R(\d{4})([ab])$') { return $null }
    $yearShort = $Matches[1].Substring(2, 2)
    $half = if ($Matches[2] -eq 'a') { '1' } else { '2' }
    return "$yearShort.$half"
}

$venvPath = if ($VenvPath) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VenvPath) } `
            else { Join-Path $repoRoot 'venv' }
$venvPython = Join-Path $venvPath 'Scripts\python.exe'

if ((Test-Path $venvPath) -and $Force) {
    Write-Host "Removing existing venv at $venvPath (-Force)..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $venvPath
}
if (Test-Path $venvPath) {
    $existing = Get-VenvPythonVersion -Path $venvPath
    if ($existing -ne $RequiredPython -or -not (Test-Path $venvPython)) {
        Write-Host "Existing venv at $venvPath uses Python $(if ($existing) { $existing } else { '(unknown)' }), not $RequiredPython -- deleting and rebuilding it..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $venvPath
    }
}

if (-not (Test-Path $venvPath)) {
    $python = Get-RequiredPython
    Write-Host "Creating virtual environment at $venvPath using Python $RequiredPython ($python)..." -ForegroundColor Cyan
    & $python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed (exit $LASTEXITCODE)." }
} else {
    Write-Host "Reusing existing Python $RequiredPython venv at $venvPath (pass -Force to delete and recreate it)." -ForegroundColor Cyan
}

if (-not (Test-Path $venvPython)) {
    throw "Expected venv Python at $venvPython but it doesn't exist -- venv creation may have failed."
}

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed (exit $LASTEXITCODE)." }

if (-not (Test-Path 'requirements.txt')) { throw "requirements.txt not found in $repoRoot" }

# matlabengine is installed separately below (version-matched to whatever
# MATLAB is actually found locally), not from requirements.txt's own pin --
# filter it out of the bulk install so a mismatched local MATLAB doesn't
# silently get the wrong matlabengine.
$reqLines = Get-Content 'requirements.txt' | Where-Object { $_ -notmatch '^\s*matlabengine\s*==' }
$filteredReq = Join-Path $env:TEMP "chip_design_requirements_$([guid]::NewGuid().ToString('N')).txt"
Set-Content -Path $filteredReq -Value $reqLines -Encoding utf8

Write-Host "Installing requirements.txt (matlabengine handled separately below)..." -ForegroundColor Cyan
Write-Host "(pins a CUDA 12.4 torch/torchvision wheel via --extra-index-url -- edit that line in requirements.txt first if you're on a different CUDA version, or just accept CPU-only wheels; see README.md)" -ForegroundColor DarkGray
try {
    & $venvPython -m pip install -r $filteredReq
    if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)." }
} finally {
    Remove-Item $filteredReq -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "Locating local MATLAB installs..." -ForegroundColor Cyan
$matlabInstalls = Find-MatlabInstalls
$matlabStatusLines = @()

if (-not $matlabInstalls) {
    Write-Host "  No local MATLAB found under $(Join-Path ${env:ProgramFiles} 'MATLAB')." -ForegroundColor Yellow
    $matlabStatusLines += "MATLAB not found -- install it (with the Image Processing Toolbox), then run:"
    $matlabStatusLines += "  $venvPython -m pip install matlabengine==<version matching your MATLAB release>"
    $matlabStatusLines += "  (release -> version: R20YYa -> YY.1.*, R20YYb -> YY.2.* -- e.g. R2026a -> matlabengine==26.1.*)"
} else {
    $chosen = $matlabInstalls | Where-Object { $_.HasImageToolbox } | Select-Object -First 1
    if (-not $chosen) {
        $chosen = $matlabInstalls | Select-Object -First 1
        Write-Host "  Found $($chosen.Release) at $($chosen.Root), but no toolbox\images folder under it -- Image Processing Toolbox may not be installed (grid_preperation's rgb2ind calls need it)." -ForegroundColor Yellow
        $matlabStatusLines += "$($chosen.Release) found, but Image Processing Toolbox not detected -- install it via MATLAB's Add-Ons before running grid_preperation."
    } else {
        Write-Host "  Found $($chosen.Release) at $($chosen.Root) (Image Processing Toolbox present)." -ForegroundColor Cyan
    }

    $engineVersion = Get-MatlabEngineVersion -Release $chosen.Release
    if (-not $engineVersion) {
        Write-Host "  Could not derive a matlabengine version from release string '$($chosen.Release)' -- install it by hand, see README.md." -ForegroundColor Yellow
        $matlabStatusLines += "Detected MATLAB release '$($chosen.Release)' didn't match the expected R20YY[ab] shape -- install matlabengine by hand for it."
    } else {
        Write-Host "  Installing matlabengine==$engineVersion.* (matched to $($chosen.Release))..." -ForegroundColor Cyan
        & $venvPython -m pip install "matlabengine==$engineVersion.*"
        $ok = $LASTEXITCODE -eq 0
        $localEngine = Join-Path $chosen.Root 'extern\engines\python'
        if (-not $ok -and (Test-Path (Join-Path $localEngine 'setup.py'))) {
            # Not on PyPI (or not for this Python): install the engine MATLAB ships itself.
            Write-Host "  Not available from PyPI -- installing the engine shipped with $($chosen.Release) ($localEngine)..." -ForegroundColor Yellow
            & $venvPython -m pip install $localEngine
            $ok = $LASTEXITCODE -eq 0
        }
        if (-not $ok) {
            Write-Host "  matlabengine for $($chosen.Release) failed to install (it supports only some Python versions: R2026a up to 3.13). See README.md." -ForegroundColor Yellow
            $matlabStatusLines += "matlabengine $engineVersion.* failed to install for detected release $($chosen.Release) -- see README.md."
        } else {
            $matlabStatusLines += "matlabengine $engineVersion.* installed, matched to detected MATLAB $($chosen.Release)."
        }
    }
}

Write-Host ""
Write-Host "Done. Remaining manual steps (see README.md's Setup section for detail):" -ForegroundColor Green
Write-Host "  1. Activate the venv in your shell:  $(Join-Path $venvPath 'Scripts\activate')  (Python $RequiredPython)"
Write-Host "  2. MATLAB: $($matlabStatusLines -join "`n     ")"
Write-Host "  3. Download the trained model from the project's Google Drive folder and place it at channels_model\model\channels_model.onnx."
Write-Host "  4. Provide your own grid_preperation\BaseGrid.cif (not tracked in git) before running placement."

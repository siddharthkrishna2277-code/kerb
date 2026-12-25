[CmdletBinding()]
param(
    [string]$Prefix = (Join-Path $env:USERPROFILE ".kerb"),
    [switch]$Local,
    [string]$Python = "python",
    [switch]$SkipPip
)

$ErrorActionPreference = "Stop"

$RepoUrl = if ($env:KERB_REPO_URL) { $env:KERB_REPO_URL } else { "https://github.com/siddharthkrishna2277-code/kerb.git" }
$RepoDir = Join-Path $Prefix "repo"
$VenvDir = Join-Path $Prefix "venv"
$BinDir = Join-Path $Prefix "bin"

$PythonCmd = Get-Command $Python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
    throw "Python not found ('$Python'). Install Python 3.12+ from python.org or pass -Python <path>."
}
$PythonBin = $PythonCmd.Source

$GccCmd = Get-Command "gcc" -ErrorAction SilentlyContinue
if (-not $GccCmd) {
    throw "No MinGW/MSYS2 gcc compiler found on PATH. Install MinGW-w64 (MSYS2) so gcc is available."
}

if (-not (Get-Command "cvc5" -ErrorAction SilentlyContinue)) {
    Write-Host "note: optional cvc5 not found (for --dual-solver). Download from https://github.com/cvc5/cvc5/releases and add to PATH."
}

New-Item -ItemType Directory -Force -Path $Prefix | Out-Null
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

if ($Local) {
    $SrcRepo = $null
    if ($PSScriptRoot) {
        $Candidate = Split-Path -Parent $PSScriptRoot
        if (Test-Path (Join-Path $Candidate "kerbc.py")) {
            $SrcRepo = $Candidate
        }
    }
    if (-not $SrcRepo -and (Test-Path (Join-Path (Get-Location).Path "kerbc.py"))) {
        $SrcRepo = (Get-Location).Path
    }
    if (-not $SrcRepo) {
        throw "-Local requires running from a Kerb repository checkout (kerbc.py not found)."
    }
    if (Test-Path $RepoDir) {
        Remove-Item -Recurse -Force $RepoDir
    }
    Copy-Item -Recurse -Force $SrcRepo $RepoDir
    foreach ($SkipDir in @(".git", ".venv", "build", ".pytest_cache")) {
        $Target = Join-Path $RepoDir $SkipDir
        if (Test-Path $Target) {
            Remove-Item -Recurse -Force $Target
        }
    }
} else {
    if (-not (Get-Command "git" -ErrorAction SilentlyContinue)) {
        throw "git is required for remote installation."
    }
    $TmpClone = Join-Path $Prefix ("repo_tmp_" + [Guid]::NewGuid().ToString("N"))
    try {
        git clone --depth 1 $RepoUrl $TmpClone
        if ($LASTEXITCODE -ne 0) {
            throw "git clone failed with exit code $LASTEXITCODE"
        }
        if (Test-Path $RepoDir) {
            Remove-Item -Recurse -Force $RepoDir
        }
        Move-Item -Force $TmpClone $RepoDir
    } finally {
        if (Test-Path $TmpClone) {
            Remove-Item -Recurse -Force $TmpClone
        }
    }
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if ($SkipPip) {
    $WrapperPy = if (Test-Path $VenvPython) { $VenvPython } else { $PythonBin }
} else {
    if (-not (Test-Path $VenvPython)) {
        & $PythonBin -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            throw "venv creation failed"
        }
    }
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install z3-solver angr
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed"
    }
    $WrapperPy = $VenvPython
}

$SkillSrc = Join-Path $RepoDir "SKILL.md"
$SkillDst = Join-Path $Prefix "SKILL.md"
if (Test-Path $SkillSrc) {
    Copy-Item -Force $SkillSrc $SkillDst
}

$KerbcPy = Join-Path $RepoDir "kerbc.py"
$ShimPath = Join-Path $BinDir "kerbc.cmd"
$ShimContent = "@echo off`r`n`"$WrapperPy`" `"$KerbcPy`" %*`r`n"
Set-Content -Path $ShimPath -Value $ShimContent -Encoding Ascii

Write-Host "Running post-install smoke checks..."
& $ShimPath --version
if ($LASTEXITCODE -ne 0) { throw "kerbc --version smoke check failed" }
& $ShimPath check (Join-Path $RepoDir "examples\linear_layer.krb")
if ($LASTEXITCODE -ne 0) { throw "kerbc check smoke check failed" }

Write-Host ""
Write-Host "Kerb installed successfully."
Write-Host "  CLI shim    : $ShimPath"
Write-Host "  Prefix      : $Prefix"
Write-Host "  GCC         : $($GccCmd.Source)"
Write-Host "  Agent guide : $SkillDst"

$PathEntries = ($env:PATH -split ";") | ForEach-Object { $_.TrimEnd("\") }
if ($PathEntries -notcontains $BinDir.TrimEnd("\")) {
    Write-Host ""
    Write-Host "Add kerbc to your PATH (this installer does not modify your profile):"
    Write-Host "  `$env:PATH = `"$BinDir;`$env:PATH`""
    Write-Host "  (Or add '$BinDir' permanently via Windows Environment Variables.)"
} else {
    Write-Host "  PATH status : $BinDir is already on PATH."
}

Write-Host ""
Write-Host "AI coding agent starter prompt:"
Write-Host "  Read $SkillDst, run kerbc pkg init my_app, and build a verified app using kerbc build --json --dual-solver."

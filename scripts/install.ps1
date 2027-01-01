[CmdletBinding()]
param(
    [string]$Prefix = (Join-Path $env:USERPROFILE ".kerb"),
    [switch]$Local,
    [string]$Python = "python",
    [switch]$SkipPip
)

$ErrorActionPreference = "Stop"

function Get-CanonicalPath([string]$PathValue) {
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        throw "path must not be empty"
    }
    if (-not [System.IO.Path]::IsPathRooted($PathValue)) {
        $PathValue = Join-Path (Get-Location).Path $PathValue
    }
    $FullPath = [System.IO.Path]::GetFullPath($PathValue)
    if ($FullPath.Length -gt 3) {
        $FullPath = $FullPath.TrimEnd('\', '/')
    }
    return $FullPath
}

$HomePath = Get-CanonicalPath $env:USERPROFILE
$Prefix = Get-CanonicalPath $Prefix
if ($Prefix -eq [System.IO.Path]::GetPathRoot($Prefix) -or $Prefix -eq $HomePath) {
    throw "refusing to install to unsafe prefix '$Prefix'"
}

$RepoUrl = if ($env:KERB_REPO_URL) { $env:KERB_REPO_URL } else { "https://github.com/siddharthkrishna2277-code/kerb.git" }
$DefaultGitRef = "v3.0.1"
$GitRef = if ($env:KERB_GIT_REF) { $env:KERB_GIT_REF } else { $DefaultGitRef }
$RepoDir = Join-Path $Prefix "repo"
$VenvDir = Join-Path $Prefix "venv"
$BinDir = Get-CanonicalPath (Join-Path $Prefix "bin")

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
    Write-Host "note: optional cvc5 not found (for --dual-solver). Kerb pins cvc5 1.1.2: download https://github.com/cvc5/cvc5/releases/download/cvc5-1.1.2/cvc5-Win64-static.zip, unzip, and add the cvc5 binary to PATH."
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
    $SrcRepo = Get-CanonicalPath $SrcRepo
    $PrefixReal = Get-CanonicalPath $Prefix
    $RepoDirReal = Get-CanonicalPath (Join-Path $PrefixReal "repo")
    $Sep = [System.IO.Path]::DirectorySeparatorChar
    if ([string]::Equals($SrcRepo, $PrefixReal, [System.StringComparison]::OrdinalIgnoreCase) -or
        [string]::Equals($SrcRepo, $RepoDirReal, [System.StringComparison]::OrdinalIgnoreCase) -or
        $SrcRepo.StartsWith($PrefixReal + $Sep, [System.StringComparison]::OrdinalIgnoreCase) -or
        $PrefixReal.StartsWith($SrcRepo + $Sep, [System.StringComparison]::OrdinalIgnoreCase) -or
        $SrcRepo.StartsWith($RepoDirReal + $Sep, [System.StringComparison]::OrdinalIgnoreCase) -or
        $RepoDirReal.StartsWith($SrcRepo + $Sep, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "install prefix ($PrefixReal) overlaps the local source repository ($SrcRepo)"
    }
    if (Test-Path $RepoDir) {
        Remove-Item -Recurse -Force $RepoDir
    }
    Copy-Item -Recurse -Force $SrcRepo $RepoDir
    foreach ($SkipDir in @(".git", ".venv", "build", ".pytest_cache", "__pycache__")) {
        $Target = Join-Path $RepoDir $SkipDir
        if (Test-Path $Target) {
            Remove-Item -Recurse -Force $Target
        }
    }
} else {
    if (-not (Get-Command "git" -ErrorAction SilentlyContinue)) {
        throw "git is required for remote installation."
    }
    if ([string]::IsNullOrWhiteSpace($RepoUrl) -or $RepoUrl.StartsWith("-") -or
        $RepoUrl.StartsWith("ext::") -or $RepoUrl.StartsWith("file://") -or
        $RepoUrl.Contains("`n") -or $RepoUrl.Contains("`r")) {
        throw "refusing unsafe repository URL '$RepoUrl'"
    }
    if ($env:KERB_GIT_REF -and ($GitRef -ne $DefaultGitRef)) {
        Write-Warning "KERB_GIT_REF overridden to '$GitRef' (default pinned release: '$DefaultGitRef')"
    }
    if ([string]::IsNullOrWhiteSpace($GitRef) -or $GitRef.StartsWith("-") -or ($GitRef -match "\s")) {
        throw "refusing unsafe KERB_GIT_REF '$GitRef'"
    }
    $TmpClone = Join-Path $Prefix ("repo_tmp_" + [Guid]::NewGuid().ToString("N"))
    try {
        if ($GitRef -match "^[0-9a-fA-F]{40}$") {
            git -c protocol.ext.allow=never -c protocol.file.allow=never -c core.hooksPath=/dev/null clone --no-checkout -- $RepoUrl $TmpClone
            if ($LASTEXITCODE -ne 0) {
                throw "git clone failed with exit code $LASTEXITCODE"
            }
            git -C $TmpClone -c protocol.ext.allow=never -c protocol.file.allow=never -c core.hooksPath=/dev/null fetch --depth 1 origin $GitRef
            if ($LASTEXITCODE -ne 0) {
                throw "git fetch pinned commit failed with exit code $LASTEXITCODE"
            }
            git -C $TmpClone checkout --detach $GitRef
            if ($LASTEXITCODE -ne 0) {
                throw "git checkout failed with exit code $LASTEXITCODE"
            }
        } else {
            git -c protocol.ext.allow=never -c protocol.file.allow=never -c core.hooksPath=/dev/null clone --depth 1 --branch $GitRef -- $RepoUrl $TmpClone
            if ($LASTEXITCODE -ne 0) {
                throw "git clone failed with exit code $LASTEXITCODE"
            }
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
    $LockFile = Join-Path $RepoDir "requirements.lock"
    if (-not (Test-Path $LockFile)) {
        throw "missing hashed dependency lockfile '$LockFile'"
    }
    & $VenvPython -m pip install --require-hashes -r $LockFile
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
$ValidateAndEscapeBatch = {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text) -or $Text -match '[\r\n\x00"&|<>^!;]') {
        throw "refusing unsafe batch shim path '$Text'"
    }
    return $Text.Replace("%", "%%")
}
$WrapperPyEsc = & $ValidateAndEscapeBatch $WrapperPy
$KerbcPyEsc = & $ValidateAndEscapeBatch $KerbcPy
$ShimContent = "@echo off`r`n`"$WrapperPyEsc`" `"$KerbcPyEsc`" %*`r`n"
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

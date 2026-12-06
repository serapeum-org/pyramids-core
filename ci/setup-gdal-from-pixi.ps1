#Requires -Version 5.1
# Install GDAL + native dependencies via pixi (conda-forge), then extract
# DLLs, headers, and data files into $env:BUILD_PREFIX so downstream steps
# (install-and-vendor-osgeo.py, setuptools, delvewheel) can find them.
#
# Runs once per cibuildwheel Windows invocation (CIBW_BEFORE_ALL).
#
# bundle-pypi-wheels.yml invokes this via `powershell -File ...` which uses
# Windows PowerShell 5.1 on the windows-2022 runner — the `#Requires`
# above documents that minimum so any future move to `pwsh` (PS 7)
# still passes, but a regression to an older PowerShell would fail
# fast instead of silently miscompiling somewhere downstream.
#
# See docs/how-to/wheel-build-flow.md for the end-to-end pipeline.

$ErrorActionPreference = "Stop"

$BuildPrefix = if ($env:BUILD_PREFIX) { $env:BUILD_PREFIX } else { "C:\gdal-prefix" }
Write-Host "=== setup-gdal-from-pixi.ps1 ==="
Write-Host "BUILD_PREFIX=$BuildPrefix"

# 1. Install pixi.
#
# Pin the version via the PIXI_VERSION env var (set in bundle-pypi-wheels.yml's
# env block; on Windows cibuildwheel runs before-all on the host so it
# inherits it directly). Run locally with
# `$env:PIXI_VERSION = "X.Y.Z"; .\ci\setup-gdal-from-pixi.ps1` -- gh must be
# authenticated first, via GH_TOKEN or `gh auth login`.
#
# Download the pinned pixi ARCHIVE from its GitHub release with an AUTHENTICATED
# `gh release download`, instead of piping prefix-dev's install.ps1: that install
# script downloads anonymously, and GitHub throttles anonymous downloads from the
# shared Actions-runner IP pool (HTTP 429), which was turning the wheel legs red.
#
# The .zip rather than the bare .exe, because upstream publishes a sha256 for
# pixi-x86_64-pc-windows-msvc.zip but none for the bare .exe: the archive is the only
# form whose bytes can be checked against an upstream digest (#1553). A release asset
# is mutable -- it can be deleted and re-uploaded under the same `v<version>` tag with
# different bytes -- so the tag pins which release we pull, and only the digest pins
# what we execute.

# Pinned SHA256 of the pixi release archives, taken from the `sha256.sum` asset of the
# matching prefix-dev/pixi release, keyed by "<version>/<asset>". A PIXI_VERSION bump
# with no entry here fails loudly below instead of silently executing an unverified
# binary. Mirrors _pixi_sha256() in ci/setup-gdal-from-pixi.sh.
$PixiSha256 = @{
    "0.68.1/pixi-x86_64-pc-windows-msvc.zip" = "71de85bd7cbf645f43a7381f1396e35a6764d508668785a46dd88d67323745b3"
}

if (-not (Get-Command pixi -ErrorAction SilentlyContinue)) {
    if (-not $env:PIXI_VERSION) {
        throw "PIXI_VERSION not set"
    }
    # Download with an AUTHENTICATED `gh` request. prefix-dev's install.ps1 fetches
    # anonymously (System.Net.WebClient), which GitHub rate-limits (HTTP 429) on the
    # shared Actions-runner IP pool — that reddened the Windows/macOS wheel builds on
    # 2026-11-13 (confirmed 429 on the same-class vcpkg download). Authenticated
    # downloads use the token's far higher limit; the 3x retry now only covers a
    # genuine transient blip, not a rate-limit wall.
    $BinDir = Join-Path $BuildPrefix "bin"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    # windows-2022 host is x86_64 (win_arm64 is built via vcpkg, not this script).
    $Asset = "pixi-x86_64-pc-windows-msvc.zip"

    # Refuse an unpinned version BEFORE fetching anything: without a digest there is
    # nothing to check the bytes against, and executing them is the whole defect.
    $ExpectedSha = $PixiSha256["$($env:PIXI_VERSION)/$Asset"]
    if (-not $ExpectedSha) {
        throw ("no pinned SHA256 for $Asset at pixi $($env:PIXI_VERSION). Add it to " +
            "`$PixiSha256 in ci/setup-gdal-from-pixi.ps1, taking the digest from the " +
            "sha256.sum asset of " +
            "https://github.com/prefix-dev/pixi/releases/tag/v$($env:PIXI_VERSION)")
    }

    $DlDir = Join-Path $BinDir ".pixi-download"
    if (Test-Path $DlDir) { Remove-Item -Recurse -Force $DlDir }
    New-Item -ItemType Directory -Force -Path $DlDir | Out-Null
    $installed = $false
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Write-Host "--- Downloading pixi $($env:PIXI_VERSION) ($Asset, attempt $attempt) ---"
        # 2>&1 | Write-Host merges gh's stderr into the output stream so a stderr line
        # cannot surface as a terminating NativeCommandError under ErrorActionPreference
        # 'Stop' and bypass the retry; success is read from $LASTEXITCODE + Test-Path only.
        & gh release download "v$($env:PIXI_VERSION)" --repo prefix-dev/pixi `
            --pattern $Asset --dir $DlDir --clobber 2>&1 | Write-Host
        if (($LASTEXITCODE -eq 0) -and (Test-Path (Join-Path $DlDir $Asset))) { $installed = $true; break }
        if ($attempt -lt 3) { Start-Sleep -Seconds ($attempt * 10) }
    }
    if (-not $installed) {
        throw ("pixi download failed after 3 attempts (see gh output above; " +
            "ensure gh is authenticated via GH_TOKEN or 'gh auth login', and that " +
            "PIXI_VERSION '$($env:PIXI_VERSION)' ships $Asset)")
    }

    # Verify before unpacking, so a tampered archive never reaches ExtractToDirectory.
    #
    # Hash through the .NET class rather than Get-FileHash. bundle-pypi-wheels.yml runs its
    # steps in pwsh 7, and cibuildwheel's before-all spawns `powershell -File` -- Windows
    # PowerShell 5.1 -- which inherits pwsh's PSModulePath. PowerShell 7's module root sits
    # ahead of Windows PowerShell's there and both ship Microsoft.PowerShell.Utility, so the
    # 7 copy shadows the 5.1 one and Get-FileHash never autoloads: "The term 'Get-FileHash'
    # is not recognized". Cmdlets the engine loads at startup (Write-Host, Test-Path,
    # Add-Type) are unaffected, which is why the script reached the digest check before
    # dying -- it reddened build-windows-wheels on every run from b297066d5 and blocked the
    # 0.86.0 release. SHA256 needs no module lookup and is identical on both engines.
    $ArchivePath = Join-Path $DlDir $Asset
    $Sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $Stream = [System.IO.File]::OpenRead($ArchivePath)
        try {
            $ActualSha = ([BitConverter]::ToString($Sha256.ComputeHash($Stream)) -replace '-', '').ToLower()
        } finally {
            $Stream.Dispose()
        }
    } finally {
        $Sha256.Dispose()
    }
    if ($ActualSha -ne $ExpectedSha) {
        throw ("pixi $Asset SHA256 mismatch -- refusing to execute it.`n" +
            "  expected $ExpectedSha`n  actual   $ActualSha")
    }
    Write-Host "pixi $Asset SHA256 verified"

    # The archive contains a single pixi.exe at its root.
    #
    # Unzip through the .NET API rather than Expand-Archive, for the same PSModulePath
    # reason as the hash above but with a nastier failure mode: Expand-Archive DOES
    # resolve here, because PowerShell 7 ships it as a script function, and then fails
    # inside itself -- with -Force that function calls ZipFile::ExtractToDirectory with a
    # third `bool overwriteFiles` argument, which .NET Framework 4.x does not have. Its
    # only 3-argument form takes a System.Text.Encoding, so the bool never binds and the
    # engine reports no 3-argument overload at all: "Cannot find an overload for
    # ExtractToDirectory and the argument count: 3". Measured on 5.1.26100.10068, which
    # offers exactly (string, string) and (string, string, Encoding), against 8 overloads
    # on pwsh 7.6.10. Extracting into a fresh directory keeps us on the 2-argument
    # overload, which both runtimes have, so no overwrite semantics are needed; the single
    # pixi.exe is then moved into place. Add-Type is required on 5.1, where the assembly
    # is not loaded by default, and is a harmless no-op on 7.
    Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue
    $UnpackDir = Join-Path $DlDir "unpacked"
    if (Test-Path $UnpackDir) { Remove-Item -Recurse -Force $UnpackDir }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ArchivePath, $UnpackDir)
    $Unpacked = Join-Path $UnpackDir "pixi.exe"
    if (-not (Test-Path $Unpacked)) {
        throw "pixi.exe not found in $Asset after extraction"
    }
    Move-Item -Path $Unpacked -Destination (Join-Path $BinDir "pixi.exe") -Force
    if (-not (Test-Path (Join-Path $BinDir "pixi.exe"))) {
        throw "pixi.exe not found in $BinDir after the move"
    }
    Remove-Item -Recurse -Force $DlDir
    $env:PATH = "$BinDir;$env:PATH"
}
pixi --version

# 2. Install the wheel-build environment using the committed pixi.lock.
Write-Host "--- Resolving wheel-build environment ---"
pixi install -e wheel-build --frozen
if ($LASTEXITCODE -ne 0) { throw "pixi install failed" }

$PixiEnv = Join-Path (Get-Location) ".pixi\envs\wheel-build"
if (-not (Test-Path $PixiEnv)) {
    throw "wheel-build env not found at $PixiEnv"
}
Write-Host "wheel-build env: $PixiEnv"

# Resolve the concrete GDAL version from the env we just materialized
# and persist it for install-and-vendor-osgeo.py. Single source of truth
# = pixi.lock — no more hardcoded duplicates in pyproject.toml or
# bundle-pypi-wheels.yml. conda-forge's Windows gdal package doesn't ship a
# usable gdal-config, so parse the version from conda-meta\gdal-X.Y.Z-*.json
# instead (the same file conda/pixi/micromamba all populate).
$GdalMeta = Get-ChildItem -Path (Join-Path $PixiEnv "conda-meta\gdal-*.json") -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $GdalMeta) {
    throw "gdal package not found in $PixiEnv\conda-meta"
}
if ($GdalMeta.BaseName -match '^gdal-(\d+\.\d+\.\d+)') {
    $GdalVersion = $Matches[1]
} else {
    throw "could not parse version from $($GdalMeta.Name)"
}
New-Item -ItemType Directory -Force -Path $BuildPrefix | Out-Null
Set-Content -Path (Join-Path $BuildPrefix "GDAL_VERSION") -Value $GdalVersion -NoNewline
Write-Host "resolved GDAL_VERSION=$GdalVersion"

# 3. Extract native artifacts into $BuildPrefix.
#
# Windows conda packages nest under Library/: Library/bin (DLLs),
# Library/include (headers), Library/lib (import .lib files),
# Library/share (data).
Write-Host "--- Extracting native artifacts into $BuildPrefix ---"

# Mirror the Library/ layout to keep paths predictable for downstream tools.
New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\bin"     | Out-Null
New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\include" | Out-Null
New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\lib"     | Out-Null
New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\share"   | Out-Null

# DLLs
Copy-Item -Path "$PixiEnv\Library\bin\*" -Destination "$BuildPrefix\Library\bin" -Recurse -Force

# Headers
Copy-Item -Path "$PixiEnv\Library\include\*" -Destination "$BuildPrefix\Library\include" -Recurse -Force

# Import libs
if (Test-Path "$PixiEnv\Library\lib") {
    Copy-Item -Path "$PixiEnv\Library\lib\*" -Destination "$BuildPrefix\Library\lib" -Recurse -Force
}

# GDAL_DATA + PROJ_DATA
Copy-Item -Path "$PixiEnv\Library\share\gdal" -Destination "$BuildPrefix\Library\share" -Recurse -Force
Copy-Item -Path "$PixiEnv\Library\share\proj" -Destination "$BuildPrefix\Library\share" -Recurse -Force

# curl CA bundle (#412). conda-forge's libcurl bakes its default CA path to
# the wheel-build env's ssl\cacert.pem, absent in the consuming env — so
# vendored-GDAL /vsicurl HTTPS reads fail to load trust anchors. Extract it
# so install-and-vendor-osgeo.py ships it and the bootstrap re-points curl.
$CaBundle = Join-Path $PixiEnv "Library\ssl\cacert.pem"
if (Test-Path $CaBundle) {
    New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\ssl" | Out-Null
    Copy-Item -Path $CaBundle -Destination "$BuildPrefix\Library\ssl\cacert.pem" -Force
} else {
    Write-Warning "CA bundle not found at $CaBundle - vendored GDAL HTTPS reads will fail (#412)"
}

# GDAL plugins (NetCDF / HDF4 / HDF5 drivers)
if (Test-Path "$PixiEnv\Library\lib\gdalplugins") {
    New-Item -ItemType Directory -Force -Path "$BuildPrefix\Library\lib\gdalplugins" | Out-Null
    Copy-Item -Path "$PixiEnv\Library\lib\gdalplugins\*" -Destination "$BuildPrefix\Library\lib\gdalplugins" -Recurse -Force
}

# 4. Diagnostic output.
Write-Host "=== setup-gdal-from-pixi.ps1 complete ==="
& "$BuildPrefix\Library\bin\gdalinfo.exe" --version
Write-Host "DLLs bundled: $((Get-ChildItem "$BuildPrefix\Library\bin\*.dll").Count)"

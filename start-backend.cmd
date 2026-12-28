@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. Complete the Python setup in README.md first. 1>&2
    exit /b 1
)
if not defined REID_DETECTOR_MANIFEST set "REID_DETECTOR_MANIFEST=data\detector-manifest.json"
if not defined REID_MODEL_MANIFEST set "REID_MODEL_MANIFEST=data\dlp02-models\reid-manifest.json"
for %%F in ("%REID_DETECTOR_MANIFEST%" "%REID_MODEL_MANIFEST%") do (
    if not exist "%%~F" (
        echo Missing model manifest "%%~F". 1>&2
        exit /b 1
    )
)

rem Use the application's defaults for data, CUDA device 0 and ports 8080/3000.
rem Custom database URLs never use the saved password for the local server.
if defined REID_DATABASE_URL goto run
set "REID_DATABASE_URL=postgresql://semantic_va@127.0.0.1:5432/reid_pipeline"
if defined PGPASSWORD goto run
set "REID_RESET_PASSWORD="
if /i "%~1"=="--reset-password" set "REID_RESET_PASSWORD=1"

powershell.exe -NoProfile -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "$dir = Join-Path $env:LOCALAPPDATA 'reid-pipeline';" ^
    "$file = Join-Path $dir 'semantic_va-5432.xml';" ^
    "if ((Test-Path -LiteralPath $file) -and !$env:REID_RESET_PASSWORD) {" ^
    "  $cred = Import-Clixml -LiteralPath $file;" ^
    "} else {" ^
    "  $password = Read-Host 'PostgreSQL password for semantic_va on 127.0.0.1:5432' -AsSecureString;" ^
    "  if (!$password.Length) { throw 'Password required.' };" ^
    "  $cred = [pscredential]::new('semantic_va', $password);" ^
    "  if ((Read-Host 'Save encrypted for this Windows user on this PC? [y/N]') -eq 'y') {" ^
    "    [void][IO.Directory]::CreateDirectory($dir);" ^
    "    $cred | Export-Clixml -LiteralPath $file;" ^
    "  };" ^
    "};" ^
    "$env:PGPASSWORD = $cred.GetNetworkCredential().Password;" ^
    "& '.\.venv\Scripts\python.exe' -m reid_pipeline.api; exit $LASTEXITCODE"
exit /b %errorlevel%

:run
".venv\Scripts\python.exe" -m reid_pipeline.api
exit /b %errorlevel%

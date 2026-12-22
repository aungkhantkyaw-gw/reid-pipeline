param(
    [string] $Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [string] $DetectorArtifact
)

$ErrorActionPreference = 'Stop'
$runnerArguments = @()
if ($DetectorArtifact) {
    $runnerArguments = @('--detector-artifact', $DetectorArtifact)
}
& $Python (Join-Path $PSScriptRoot 'verify_cuda.py') @runnerArguments
if ($LASTEXITCODE -ne 0) {
    throw "DLP-01 CUDA verification exited with code $LASTEXITCODE."
}

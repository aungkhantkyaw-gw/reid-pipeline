param(
    [string] $Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [string] $DetectorArtifact
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$Python = (Resolve-Path -LiteralPath $Python).Path
$fixtures = Join-Path $repo 'tests\fixtures\dlp01'
$results = Join-Path $repo 'data\dlp01-verification'
$recording = Join-Path $fixtures 'detector-recording.mp4'

if (-not $DetectorArtifact) {
    $DetectorArtifact = Join-Path $results 'detector.pt'
}
if (-not (Test-Path -LiteralPath $DetectorArtifact -PathType Leaf)) {
    throw "Detector artifact not found at '$DetectorArtifact'. Pass -DetectorArtifact with the path to the project detector.pt file."
}

$pin = Get-Content -LiteralPath (Join-Path $fixtures 'manifest.json') -Raw | ConvertFrom-Json
$pin.artifact = (Resolve-Path -LiteralPath $DetectorArtifact).Path
$pin.labels = Join-Path $fixtures $pin.labels
$null = New-Item -ItemType Directory -Path $results -Force
$run = '{0}-{1}' -f (Get-Date -Format 'yyyyMMdd-HHmmss-fff'), $PID
$manifest = Join-Path $results "detector-manifest-$run.json"
[System.IO.File]::WriteAllText($manifest, ($pin | ConvertTo-Json), [System.Text.UTF8Encoding]::new($false))
$report = Join-Path $results "cuda-results-$run.xml"
$testCases = @(
    'tests/test_native_video.py::test_TC4_nvdec_orders_display_frames_with_a_file_relative_clock'
    'tests/test_native_video.py::test_TC10_detector_applies_pinned_contract_to_a_sampled_cuda_frame'
)

$previousManifest = $env:REID_TEST_DETECTOR_MANIFEST
$previousRecording = $env:REID_TEST_DETECTOR_RECORDING
Push-Location $repo
try {
    $env:REID_TEST_DETECTOR_MANIFEST = $manifest
    $env:REID_TEST_DETECTOR_RECORDING = $recording
    & $Python -m pytest -q -rs --junitxml $report @testCases
    if ($LASTEXITCODE -ne 0) { throw "DLP-01 CUDA tests failed. Report: $report" }

    $resultsXml = [xml] (Get-Content -LiteralPath $report -Raw)
    $cases = $resultsXml.SelectNodes('//testcase')
    $nonpassing = $resultsXml.SelectNodes('//testcase[skipped or failure or error]')
    if ($cases.Count -ne 2 -or $nonpassing.Count -ne 0) {
        throw "DLP-01 CUDA verification requires two passing cases. Report: $report"
    }
    Write-Output "DLP-01 CUDA verification passed. Report: $report"
}
finally {
    $env:REID_TEST_DETECTOR_MANIFEST = $previousManifest
    $env:REID_TEST_DETECTOR_RECORDING = $previousRecording
    Pop-Location
}

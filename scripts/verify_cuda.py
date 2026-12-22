"""Run the two native DLP-01 acceptance cases with the pinned detector."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "dlp01"
RESULTS = REPO / "data" / "dlp01-verification"
CASES = [
    "tests/test_native_video.py::test_TC4_nvdec_orders_display_frames_with_a_file_relative_clock",
    "tests/test_native_video.py::test_TC10_detector_applies_pinned_contract_to_a_sampled_cuda_frame",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detector-artifact",
        type=Path,
        default=RESULTS / "detector.pt",
        help="Path to the pinned detector.pt file (default: data/dlp01-verification/detector.pt).",
    )
    artifact = parser.parse_args().detector_artifact
    if not artifact.is_file():
        parser.error(f"Detector artifact not found at '{artifact}'. Pass --detector-artifact with its path.")

    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact"] = str(artifact.absolute())
    manifest["labels"] = str(FIXTURES / manifest["labels"])

    RESULTS.mkdir(parents=True, exist_ok=True)
    run = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}"
    manifest_path = RESULTS / f"detector-manifest-{run}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = RESULTS / f"cuda-results-{run}.xml"

    env = os.environ.copy()
    env["REID_TEST_DETECTOR_MANIFEST"] = str(manifest_path)
    env["REID_TEST_DETECTOR_RECORDING"] = str(FIXTURES / "detector-recording.mp4")
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "--junitxml", str(report), *CASES],
        cwd=REPO,
        env=env,
        check=False,
    )
    if completed.returncode:
        print(f"DLP-01 CUDA tests failed. Report: {report}", file=sys.stderr)
        return completed.returncode

    cases = ET.parse(report).findall(".//testcase")
    if len(cases) != len(CASES) or any(
        case.find(tag) is not None for case in cases for tag in ("skipped", "failure", "error")
    ):
        print(f"DLP-01 CUDA verification requires two passing cases. Report: {report}", file=sys.stderr)
        return 1

    print(f"DLP-01 CUDA verification passed. Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

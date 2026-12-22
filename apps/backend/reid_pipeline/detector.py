from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .video import CapabilityError


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class TorchDetector:
    def __init__(self, manifest: Path | None, gpu: int):
        self.manifest = manifest
        self.gpu = gpu

    def initialize(self, torch):
        self.torch = torch
        if self.manifest is None:
            raise CapabilityError("detector_unavailable", "Configure a local object detector manifest.")
        try:
            config = json.loads(self.manifest.read_text(encoding="utf-8"))
            directory = self.manifest.resolve().parent
            artifact = directory / config["artifact"]
            labels = directory / config["labels"]
            artifact_identity = sha256_file(artifact)
            labels_identity = sha256_file(labels)
            if artifact_identity != config["sha256"] or labels_identity != config["labels_sha256"]:
                raise ValueError("Detector artifact or label digest mismatch.")
            names = json.loads(labels.read_text(encoding="utf-8"))
            if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
                raise ValueError("Detector labels must be a nonempty string array.")
            self.height = int(config.get("input_height", 384))
            self.min_score = float(config.get("min_score", 0.25))
            if not 32 <= self.height <= 2048 or not 0 <= self.min_score <= 1:
                raise ValueError("Detector geometry or score threshold is invalid.")
            import torchvision  # noqa: F401 - register TorchScript detector operators

            torch._C._jit_set_profiling_executor(False)
            torch._C._jit_set_profiling_mode(False)
            self.module = torch.jit.load(str(artifact), map_location=f"cuda:{self.gpu}").eval()
            self.labels = names
            self.identity = {
                "artifact": artifact_identity, "labels": labels_identity,
                "input_height": self.height, "min_score": self.min_score,
            }
        except (ImportError, OSError, RuntimeError, AttributeError, KeyError, TypeError, ValueError) as exc:
            message = "The configured object detector could not be verified or loaded."
            _, _, detail = str(exc).partition("Unknown builtin op:")
            operator = detail.lstrip().partition("\n")[0].strip().removesuffix(".")
            if isinstance(exc, RuntimeError) and operator:
                message = (
                    f"The detector requires TorchScript operator {operator}, "
                    f"which is unavailable in PyTorch {torch.__version__}. "
                    "Install PyTorch and TorchVision versions compatible with the detector artifact."
                )
            raise CapabilityError("detector_unavailable", message) from exc

    def detect(self, rgb) -> list[Detection]:
        _, height, width = rgb.shape
        target_width = max(1, round(width * self.height / height))
        if target_width > 8192:
            raise ValueError("Detector input aspect ratio is unsupported.")
        torch = self.torch
        with torch.inference_mode():
            values = rgb.unsqueeze(0).float().div_(255.0)
            if (height, width) != (self.height, target_width):
                values = torch.nn.functional.interpolate(
                    values, size=(self.height, target_width), mode="bilinear", align_corners=False,
                )
            boxes, scores, labels = self.module(values)
            if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != labels.shape or scores.shape != boxes.shape[:1]:
                raise ValueError("The configured detector returned an invalid output shape.")
            keep = scores >= self.min_score
            return self._observations(boxes[keep].cpu().tolist(), scores[keep].cpu().tolist(), labels[keep].cpu().tolist())

    def _observations(self, boxes, scores, labels) -> list[Detection]:
        observations = []
        for box, score, label_id in zip(boxes, scores, labels, strict=True):
            if not math.isfinite(score) or not all(math.isfinite(value) for value in box):
                continue
            index = int(label_id)
            if index < 0 or index >= len(self.labels):
                raise ValueError("The configured detector returned a class outside its label manifest.")
            x1, y1, x2, y2 = (max(0.0, min(1.0, value)) for value in box)
            if x2 > x1 and y2 > y1:
                observations.append(Detection(self.labels[index], score, (x1, y1, x2, y2)))
        return observations

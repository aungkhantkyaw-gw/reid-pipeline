from dataclasses import dataclass
import hashlib
import json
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


DETECTION_CLASSES = ("person", "car", "truck", "bus", "motorcycle", "bicycle")


def detector_input_width(width: int, height: int, input_height: int) -> int:
    """Preserve the source aspect ratio, rounding the detector width to an even pixel count."""
    return max(round(width * input_height / height / 2) * 2, 2)


def _resize(frame, size: int):
    """(3, H, W) uint8 cuda -> (3, size, W') uint8 cuda, aspect preserved.

    `size` is the target HEIGHT; the width follows from the source aspect.
    Squeezing 1920x1080 into a square made every person half again as wide as
    they are, which is not a shape a COCO detector has ever been shown.

    On the decoder thread and on the GPU. This is the whole reason the queue is
    bounded in megabytes rather than gigabytes: 1080p is 5.9 MiB a frame and
    640x1138 is 2.2 MiB.
    """
    import torch
    import torch.nn.functional as F

    h, w = frame.shape[-2:]
    out_w = detector_input_width(w, h, size)
    small = F.interpolate(frame.unsqueeze(0).float(), size=(size, out_w),
                          mode="bilinear", align_corners=False, antialias=True)
    small = small.squeeze(0).round().clamp(0, 255).to(torch.uint8)
    return small, (w / out_w, h / size)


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
            self.height = int(config.get("input_height", 640))
            self.min_score = float(config.get("min_score", 0.35))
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

    def detect_photo(self, image) -> list[Detection]:
        import numpy as np
        from PIL import Image
        from .references import MAX_PIXELS, SearchError

        width = detector_input_width(image.width, image.height, self.height)
        if width * self.height > MAX_PIXELS:
            raise SearchError(413, "photo_too_large", "The photo is too wide for the detector input height.")
        reduced = image.resize((width, self.height), Image.Resampling.BILINEAR)
        rgb = self.torch.from_numpy(np.array(reduced)).permute(2, 0, 1).contiguous()
        return self._infer(rgb.to(f"cuda:{self.gpu}"))

    def detect(self, rgb) -> list[Detection]:
        with self.torch.inference_mode():
            tensor, _ = _resize(rgb, self.height)
            return self._infer(tensor)

    def _infer(self, tensor):
        with self.torch.inference_mode():
            boxes, scores, labels = self.module(tensor.unsqueeze(0).float() / 255.0)
            if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != labels.shape or scores.shape != boxes.shape[:1]:
                raise ValueError("The configured detector returned an invalid output shape.")
            keep = scores >= self.min_score
            return self._observations(boxes[keep].cpu().tolist(), scores[keep].cpu().tolist(), labels[keep].cpu().tolist())

    def _observations(self, boxes, scores, labels) -> list[Detection]:
        observations = []
        for box, score, label_id in zip(boxes, scores, labels, strict=True):
            index = int(label_id)
            if 0 <= index < len(self.labels) and self.labels[index] in DETECTION_CLASSES:
                observations.append(Detection(self.labels[index], float(score), tuple(float(v) for v in box)))
        return observations

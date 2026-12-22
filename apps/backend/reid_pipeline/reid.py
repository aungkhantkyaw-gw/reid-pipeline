from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .detector import sha256_file
from .video import CapabilityError


CLASS_FAMILIES = {"person": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle"}
CONTRACTS = {
    "person": ("market1501-sbs-r50-ibn", (384, 128), "fastreid-rgb-bicubic-384x128-0-255-v1"),
    "vehicle": ("veri-sbs-r50-ibn", (256, 256), "fastreid-rgb-bicubic-256x256-0-255-v1"),
}
DIMENSION = 2048
BATCH_SIZE = 4


@dataclass(frozen=True)
class ModelIdentity:
    family: str
    key: str
    checkpoint: str
    preprocess: str


UNSUPPORTED = ModelIdentity("unsupported", "unsupported-class-v1", "none", "none")


@dataclass(frozen=True)
class IdentityInput:
    key: object
    label: str
    rgb: Image.Image


@dataclass(frozen=True)
class IdentityResult:
    key: object
    model: ModelIdentity
    state: str
    vector: list[float] | None = None
    failure: str | None = None


def prepare_inputs(inputs, size):
    height, width = size
    return np.ascontiguousarray(np.stack([
        np.asarray(item.rgb.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32).transpose(2, 0, 1)
        for item in inputs
    ]))


class ReidEncoder:
    def __init__(self, manifest: Path | None, gpu: int):
        self.manifest = manifest
        self.device = f"cuda:{gpu}"
        self.models = {}
        self.status = {"available": False, "code": "starting", "message": "ReID models are starting."}

    def initialize(self, torch):
        self.torch = torch
        try:
            self.models = self._load_models()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.models = {}
            self.status = {
                "available": False, "code": "reid_unavailable",
                "message": "Configure verified person and vehicle ReID artifacts with the direct-resize manifest.",
            }
            raise CapabilityError(self.status["code"], self.status["message"]) from exc
        self.status = {"available": True}

    def _load_models(self):
        if self.manifest is None:
            raise ValueError("Missing ReID manifest")
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "torchscript":
            raise ValueError("ReID artifacts must be TorchScript")
        models = {}
        for family, (version, size, preprocess) in CONTRACTS.items():
            entry = data[family]
            name = entry["artifact"]
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".pt"):
                raise ValueError("Invalid ReID artifact filename")
            artifact, checkpoint = entry["artifact_sha256"], entry["checkpoint_sha256"]
            if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                       for value in (artifact, checkpoint)):
                raise ValueError("Invalid ReID artifact or checkpoint identity")
            if (tuple(entry["size_hw"]) != size or entry["preprocess_version"] != preprocess
                    or entry.get("output_dimensions", DIMENSION) != DIMENSION):
                raise ValueError("ReID manifest does not match the direct-resize contract")
            path = self.manifest.parent / name
            if sha256_file(path) != artifact:
                raise ValueError("ReID artifact digest mismatch")
            key = hashlib.sha256(json.dumps([family, version, artifact, checkpoint, preprocess, size, DIMENSION])
                                 .encode("utf-8")).hexdigest()
            identity = ModelIdentity(family, key, checkpoint, preprocess)
            module = self.torch.jit.load(str(path), map_location="cpu").to(self.device).eval()
            with self.torch.inference_mode():
                sample = self.torch.full((1, 3, *size), 128.0, dtype=self.torch.float32, device=self.device)
                output = module(sample)
                if self._normalize(output, 1)[0] is None:
                    raise ValueError("ReID artifact returned an invalid readiness vector")
            models[family] = identity, module
        return models

    def model_for(self, label):
        family = CLASS_FAMILIES.get(label)
        return self.models[family][0] if family else UNSUPPORTED

    def active_identities(self):
        identities = {label: self.model_for(label).key for label in CLASS_FAMILIES}
        identities["*"] = UNSUPPORTED.key
        return identities

    def vectorize(self, inputs, stop):
        if len(inputs) > BATCH_SIZE:
            raise ValueError("ReID work must be submitted as a bounded batch")
        results = {}
        batches = {}
        for item in inputs:
            model = self.model_for(item.label)
            if model == UNSUPPORTED:
                results[item.key] = IdentityResult(item.key, model, "skipped", failure="unsupported_class")
            elif item.rgb.mode != "RGB" or min(item.rgb.size) <= 0:
                results[item.key] = IdentityResult(item.key, model, "failed", failure="invalid_crop")
            else:
                batches.setdefault(model.family, []).append(item)

        for family, batch in batches.items():
            if stop.is_set():
                break
            model, module = self.models[family]
            try:
                pixels = prepare_inputs(batch, CONTRACTS[family][1])
                if stop.is_set():
                    break
                with self.torch.inference_mode():
                    output = module(self.torch.from_numpy(pixels).to(self.device))
                vectors = self._normalize(output, len(batch))
            except (OSError, ValueError, RuntimeError):
                results.update((item.key, IdentityResult(item.key, model, "failed", failure="reid_inference_failed"))
                               for item in batch)
                continue
            for item, vector in zip(batch, vectors, strict=True):
                results[item.key] = (
                    IdentityResult(item.key, model, "succeeded", vector) if vector is not None
                    else IdentityResult(item.key, model, "failed", failure="invalid_vector")
                )
        return [results[item.key] for item in inputs if item.key in results]

    def _normalize(self, output, count):
        torch = self.torch
        if (not isinstance(output, torch.Tensor) or output.shape != (count, DIMENSION)
                or output.dtype != torch.float32):
            raise ValueError("Invalid ReID output shape or dtype")
        norms = torch.linalg.vector_norm(output, dim=1)
        valid = torch.isfinite(output).all(dim=1) & torch.isfinite(norms) & (norms > 0)
        safe_norms = torch.where(valid, norms, 1)
        normalized = (output / safe_norms[:, None]).detach().cpu().tolist()
        return [vector if usable else None for usable, vector in zip(valid.cpu().tolist(), normalized, strict=True)]

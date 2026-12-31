from dataclasses import dataclass
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    dsn: str
    media_root: Path
    detector_manifest: Path | None = None
    gpu: int = 0
    max_upload_bytes: int = 10 * 1024**3
    sample_fps: float = 2.0
    window_sec: float = 5.0
    stride_sec: float = 4.0
    api_port: int = 8080
    web_port: int = 3000
    reid_manifest: Path | None = None
    zones_path: Path | None = None
    scene_model: str = "auto"
    reference_ttl: int = 86400
    reference_max_bytes: int = 1_000_000_000
    store_raw_detections: bool = False

    def __post_init__(self):
        dimensions = (self.sample_fps, self.window_sec, self.stride_sec)
        if any(not math.isfinite(value) or value <= 0 for value in dimensions):
            raise ValueError("Sampling, window and stride must be finite and positive.")
        if self.stride_sec > self.window_sec:
            raise ValueError("Window stride cannot exceed window length.")
        if self.max_upload_bytes < 1 or self.gpu < 0:
            raise ValueError("Upload limit must be positive and the GPU index non-negative.")
        if not (1 <= self.reference_ttl < 2**31 and 1 <= self.reference_max_bytes < 2**63):
            raise ValueError("Reference cache limits must be positive.")
        if not all(1 <= port <= 65535 for port in (self.api_port, self.web_port)):
            raise ValueError("Local service ports must be between 1 and 65535.")

    @classmethod
    def from_env(cls, *, dsn: str | None = None):
        if dsn is None:
            dsn = os.environ.get("REID_DATABASE_URL", "")
        if not dsn.strip():
            raise ValueError("Provide a non-empty --dsn or set REID_DATABASE_URL.")
        media_root = Path(os.environ.get("REID_MEDIA_ROOT", "data"))
        raw = os.environ.get("REID_STORE_RAW_DETECTIONS", "false").strip().lower()
        if raw not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError("Set REID_STORE_RAW_DETECTIONS to true or false.")
        manifest = os.environ.get("REID_DETECTOR_MANIFEST") or media_root / "detector-manifest.json"
        reid_manifest = os.environ.get("REID_MODEL_MANIFEST") or media_root / "dlp02-models" / "reid-manifest.json"
        return cls(
            dsn=dsn,
            store_raw_detections=raw in {"true", "1", "yes", "on"},
            scene_model=os.environ.get("REID_SCENE_MODEL", "auto"),
            reference_ttl=int(os.environ.get("REID_REFERENCE_TTL", 86400)),
            reference_max_bytes=int(os.environ.get("REID_REFERENCE_MAX_BYTES", 1_000_000_000)),
            zones_path=Path(os.environ.get("REID_ZONES_PATH", "zones.yaml")),
            media_root=media_root,
            detector_manifest=Path(manifest),
            reid_manifest=Path(reid_manifest),
            gpu=int(os.environ.get("REID_CUDA_DEVICE", "0")),
            max_upload_bytes=int(os.environ.get("REID_MAX_UPLOAD_BYTES", str(10 * 1024**3))),
            sample_fps=float(os.environ.get("REID_DETECTION_FPS", "2")),
            window_sec=float(os.environ.get("REID_WINDOW_SECONDS", "5")),
            stride_sec=float(os.environ.get("REID_WINDOW_STRIDE_SECONDS", "4")),
            api_port=int(os.environ.get("REID_API_PORT", "8080")),
            web_port=int(os.environ.get("REID_WEB_PORT", "3000")),
        )

"""Offline Cosmos scene indexing and search on the recording worker."""
from collections import deque
import hashlib
import logging
from pathlib import Path

import numpy as np


def load_scene(settings):
    name = settings.scene_model
    if name == "off":
        return None
    try:
        if name == "auto":
            from huggingface_hub import snapshot_download
            name = snapshot_download("nvidia/Cosmos-Embed1-448p", local_files_only=True)
        return SceneEncoder(Path(name), settings.gpu)
    except Exception:
        if settings.scene_model != "auto":
            raise
        logging.getLogger(__name__).warning("No usable cached Cosmos model. Scene ranking is disabled.", exc_info=True)
        return None


class SceneEncoder:
    def __init__(self, root, gpu):
        from .cosmos import Embedder
        from .detector import sha256_file

        if not (root / "config.json").is_file():
            raise ValueError("REID_SCENE_MODEL must point to a local Cosmos model directory.")
        manifest = [(p.name, sha256_file(p)) for p in sorted(root.iterdir())
                    if p.is_file() and p.suffix in {".safetensors", ".bin", ".json", ".py", ".model"}]
        self.key = hashlib.sha256(str(("cosmos-448-8-v1", manifest)).encode()).hexdigest()
        self.encoder = Embedder(str(root), device=f"cuda:{gpu}")

    def clip(self, frames):
        import torch
        batch = torch.stack(frames).unsqueeze(0)
        return self.encoder.embed_clips(batch)[0].cpu().tolist()

    def text(self, text):
        return self.encoder.embed_texts([text])[0].cpu().tolist()


class SceneWindow:
    def __init__(self, encoder, seconds):
        self.encoder = encoder
        self.seconds = seconds
        self.frames = deque(maxlen=max(8, int(seconds * 120)))

    def push(self, frame):
        self.frames.append(frame)
        while frame.offset_sec - self.frames[0].offset_sec > self.seconds:
            self.frames.popleft()

    def vector(self):
        if len(self.frames) < 8:
            return None
        indices = np.linspace(0, len(self.frames) - 1, 8, dtype=int)
        return self.encoder.clip([self.frames[i].rgb for i in indices])

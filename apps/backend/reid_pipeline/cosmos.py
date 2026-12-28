"""Cosmos-Embed1 wrapper. GPU preprocessing plus video and text embedding.

No `.cpu()`, `.numpy()`, `.item()` or `.tolist()` in this module.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

log = logging.getLogger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def preprocess_gpu(frames: torch.Tensor, resize: int, dtype: torch.dtype) -> torch.Tensor:
    """(B, T, 3, H, W) uint8 cuda -> (B, T, 3, resize, resize) dtype cuda.

    Replicates the model's own preprocessing exactly. Per
    preprocessing_embed1.py that is only Resize(bilinear, antialias=True)
    followed by float() / 255.0 -- there is NO mean/std normalisation, and
    adding any would silently shift every embedding.
    """
    assert frames.ndim == 5 and frames.is_cuda and frames.dtype == torch.uint8, \
        f"expected (B,T,3,H,W) uint8 cuda, got {frames.shape} {frames.dtype} {frames.device}"
    b, t = frames.shape[:2]
    x = frames.reshape(b * t, 3, *frames.shape[-2:]).float()
    x = F.interpolate(x, size=(resize, resize), mode="bilinear",
                      align_corners=False, antialias=True)
    return (x / 255.0).reshape(b, t, 3, resize, resize).to(dtype)


class Embedder:
    def __init__(
        self,
        model_id: str = "nvidia/Cosmos-Embed1-448p",
        resize: int = 448,
        num_frames: int = 8,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.resize = resize
        self.num_frames = num_frames
        self.device = torch.device(device)
        self.dtype = _DTYPES[dtype]

        log.info("loading %s (%s)", model_id, dtype)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
            .to(self.device, dtype=self.dtype)
            .eval()
        )
        self._warmup()

    def _warmup(self) -> None:
        """Burn the first forward pass here rather than in a measurement.

        WHAT is warmed follows the device, because the two do different work.
        On a GPU the first video pass includes kernel autotuning, which is the
        cost worth absorbing; `synchronize` is what makes the timing honest.

        On a CPU there is no autotuning, and a `(1, 8, 3, 448, 448)` video pass
        is simply expensive -- for a search process, which only ever embeds
        text, it is expensive and pointless. So the CPU warms the text path
        instead: the thing it will actually do.

        `torch.cuda.synchronize` used to run unconditionally, and on a CPU
        device it raises `Expected a cuda device, but got: cpu` -- which is the
        whole reason `Embedder(device="cpu")` could not be constructed at all.
        """
        if self.device.type != "cuda":
            with torch.no_grad():
                batch = self.processor(text=["warmup"], return_tensors="pt")
                self.model.get_text_embeddings(
                    **{k: v.to(self.device) for k, v in batch.items()})
            log.info("warmup done (text path, %s)", self.device)
            return

        dummy = torch.zeros(
            (1, self.num_frames, 3, self.resize, self.resize),
            device=self.device, dtype=self.dtype,
        )
        with torch.no_grad():
            self.model.get_video_embeddings(videos=dummy)
        torch.cuda.synchronize(self.device)
        log.info("warmup done")

    @torch.no_grad()
    def embed_clips(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) uint8 cuda -> (B, D) float32 cuda, L2-normalised."""
        x = preprocess_gpu(frames, self.resize, self.dtype)
        out = self.model.get_video_embeddings(videos=x)
        return F.normalize(out.visual_proj.float(), dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        """list[str] -> (R, D) float32 cuda, L2-normalised."""
        batch = self.processor(text=texts, return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model.get_text_embeddings(**batch)
        return F.normalize(out.text_proj.float(), dim=-1)

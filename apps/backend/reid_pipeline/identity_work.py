from hashlib import sha256
from io import BytesIO

from PIL import Image

from .reid import BATCH_SIZE, UNSUPPORTED, IdentityInput, IdentityResult


class IdentityIndexer:
    def __init__(self, database, media, encoder):
        self.database, self.media, self.encoder = database, media, encoder

    def prepare(self, connection, job):
        return self.database.activate_identity_models(connection, job, self.encoder.active_identities())

    def embed_batch(self, connection, job, stop):
        crops = self.database.evidence.pending(connection, job["id"], BATCH_SIZE)
        if not crops or stop.is_set():
            return False
        inputs, outcomes = [], []
        for crop in crops:
            if stop.is_set():
                return False
            key = crop["track_key"], crop["revision"], crop["snapshot_key"]
            model = self.encoder.model_for(crop["object_class"])
            if model == UNSUPPORTED:
                outcomes.append(IdentityResult(key, model, "skipped", failure="unsupported_class"))
                continue
            try:
                path = self.media.resolve(crop["snapshot_key"])
                data = path.read_bytes()
                if sha256(data).hexdigest() != (crop["snapshot_sha256"] or path.stem):
                    raise ValueError("Crop digest mismatch")
                with Image.open(BytesIO(data), formats=["JPEG"]) as image:
                    rgb = image.convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                outcomes.append(IdentityResult(key, model, "failed", failure="crop_unavailable"))
                continue
            inputs.append(IdentityInput(key, crop["object_class"], rgb))

        outcomes.extend(self.encoder.vectorize(inputs, stop))
        for outcome in outcomes:
            if stop.is_set():
                return False
            self.database.evidence.save_outcome(connection, job, outcome)
        return True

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
            key = crop["track_id"], crop["revision"]
            model = self.encoder.model_for(crop["object_class"])
            if model == UNSUPPORTED:
                outcomes.append(IdentityResult(key, model, "skipped", failure="unsupported_class"))
                continue
            try:
                with Image.open(self.media.resolve(crop["snapshot_key"]), formats=["JPEG"]) as image:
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

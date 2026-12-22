from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import BinaryIO
from uuid import UUID


class InvalidMedia(ValueError):
    pass


class UploadTooLarge(InvalidMedia):
    pass


@dataclass(frozen=True)
class StagedRecording:
    path: Path
    content_identity: str


class MediaStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.staging = self.root / ".staging"
        self.staging.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def stage_recording(self, source: BinaryIO, limit: int):
        digest = hashlib.sha256()
        total = 0
        descriptor, filename = tempfile.mkstemp(dir=self.staging)
        path = Path(filename)
        try:
            with os.fdopen(descriptor, "wb") as output:
                while block := source.read(1024 * 1024):
                    total += len(block)
                    if total > limit:
                        raise UploadTooLarge("The recording exceeds the configured upload limit.")
                    digest.update(block)
                    output.write(block)
                if total == 0:
                    raise InvalidMedia("Choose a nonempty recording.")
                output.flush()
                os.fsync(output.fileno())
            yield StagedRecording(path, digest.hexdigest())
        finally:
            path.unlink(missing_ok=True)

    def resolve(self, key: str) -> Path:
        relative = PurePosixPath(key)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts or "\\" in key or ":" in key:
            raise InvalidMedia("Invalid managed media key.")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise InvalidMedia("Invalid managed media key.")
        return path

    def promote_recording(self, staged: StagedRecording, recording_id: UUID) -> str:
        key = f"recordings/{recording_id}.video"
        self._publish(staged.path, self.resolve(key))
        return key

    def publish_crop(self, track_id: UUID, jpeg: bytes) -> str:
        content_identity = hashlib.sha256(jpeg).hexdigest()
        key = f"crops/{track_id}/{content_identity}.jpg"
        destination = self.resolve(key)
        if destination.is_file():
            if destination.read_bytes() != jpeg:
                raise OSError("The managed snapshot does not match its content identity.")
            return key
        descriptor, filename = tempfile.mkstemp(dir=self.staging)
        temporary = Path(filename)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(jpeg)
                output.flush()
                os.fsync(output.fileno())
            self._publish(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return key

    @staticmethod
    def _publish(temporary: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, destination)
        if os.name != "nt":
            descriptor = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

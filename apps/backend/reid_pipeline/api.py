from contextlib import asynccontextmanager
from datetime import datetime
from ipaddress import ip_address
import logging
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import psycopg
import uvicorn

from .config import Settings
from .ingest import IngestionService, build_service
from .media import InvalidMedia, UploadTooLarge
from .video import CapabilityError


log = logging.getLogger(__name__)
LOCAL_NAMES = frozenset(("127.0.0.1", "localhost", "::1"))


def failure(status, code, message):
    return JSONResponse({"code": code, "message": message}, status_code=status)


def local_request(request: Request, settings: Settings) -> bool:
    try:
        if request.client is None or not ip_address(request.client.host).is_loopback:
            return False
        host = urlsplit("//" + request.headers.get("host", ""))
        if host.hostname not in LOCAL_NAMES or host.username or host.password or host.path or host.query or host.fragment:
            return False
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin is not None:
            parsed = urlsplit(origin)
            return (
                parsed.scheme == "http" and parsed.hostname in LOCAL_NAMES
                and not parsed.username and not parsed.password and not parsed.path
                and not parsed.query and not parsed.fragment and parsed.port in (settings.api_port, settings.web_port)
            )
        return True
    except ValueError:
        return False


def create_app(ingestion: IngestionService) -> FastAPI:
    settings = ingestion.settings

    @asynccontextmanager
    async def lifespan(_app):
        ingestion.worker.start()
        try:
            yield
        finally:
            ingestion.worker.close()

    app = FastAPI(title="Standalone ReID ingestion", version="1", lifespan=lifespan)

    @app.middleware("http")
    async def restrict_local_access(request, call_next):
        if not local_request(request, settings):
            return failure(403, "local_access_only", "Use the service from the installation machine.")
        if request.method == "POST" and request.url.path == "/v1/imports":
            size = request.headers.get("content-length")
            if size is not None and (not size.isdecimal() or len(size) > 20):
                return failure(400, "invalid_upload", "Invalid recording upload length.")
            if size is not None and int(size) > settings.max_upload_bytes + 64 * 1024:
                return failure(413, "upload_too_large", "The recording exceeds the configured upload limit.")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        return failure(422, "invalid_request", "Check the recording, source identifier or recording start.")

    @app.exception_handler(psycopg.Error)
    async def db_unavailable(_request, exc):
        log.error("HTTP request could not complete against the local index", exc_info=exc)
        return failure(503, "index_unavailable", "The local recording index is unavailable.")

    @app.get("/v1/capabilities")
    def read_capabilities():
        pending = {"available": False, "code": "capability_pending"}
        return {"import": ingestion.worker.import_status(), "reid": ingestion.worker.reid_status(), "scene": pending, "media": pending}

    @app.post("/v1/imports", status_code=202)
    def register_import(
        file: UploadFile = File(),
        source_key: str = Form(),
        recorded_start: datetime | None = Form(default=None),
    ):
        try:
            return ingestion.accept(file.file, source_key, recorded_start)
        except CapabilityError as exc:
            return failure(503, exc.code, str(exc))
        except UploadTooLarge as exc:
            return failure(413, "upload_too_large", str(exc))
        except InvalidMedia as exc:
            return failure(422, "invalid_recording", str(exc))
        except OSError:
            log.exception("The recording file could not be published")
            return failure(503, "media_unavailable", "The local recording library could not save the file.")
        finally:
            file.file.close()

    @app.get("/v1/imports")
    def list_imports(limit: int = Query(100, ge=1, le=100)):
        return {"jobs": ingestion.database.progress(None, limit)}

    @app.get("/v1/imports/{job_id}")
    def read_progress(job_id: UUID):
        jobs = ingestion.database.progress(job_id, 1)
        if not jobs:
            return failure(404, "job_not_found", "The recording import was not found.")
        return jobs[0]

    return app


def main():
    settings = Settings.from_env()
    uvicorn.run(
        create_app(build_service(settings)), host="127.0.0.1", port=settings.api_port,
        proxy_headers=False, workers=1,
    )


if __name__ == "__main__":
    main()

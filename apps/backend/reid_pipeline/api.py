import argparse
from contextlib import asynccontextmanager
from datetime import datetime
from ipaddress import ip_address
import logging
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import psycopg
import uvicorn

from .config import Settings
from .ingest import IngestionService, build_service
from .match_media import match_content
from .media import InvalidMedia, UploadTooLarge
from .search import PHOTO_BYTES, Search, SearchError, SearchRequest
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

    app = FastAPI(title="Standalone ReID", version="1", lifespan=lifespan)
    search = Search(ingestion)
    private = {"Cache-Control": "no-store"}

    @app.middleware("http")
    async def restrict_local_access(request, call_next):
        if not local_request(request, settings):
            return failure(403, "local_access_only", "Use the service from the installation machine.")
        if request.method == "POST" and request.url.path in ("/v1/imports", "/v1/references"):
            limit = PHOTO_BYTES if request.url.path == "/v1/references" else settings.max_upload_bytes
            size = request.headers.get("content-length")
            if size is not None and (not size.isdecimal() or len(size) > 20):
                return failure(400, "invalid_upload", "Invalid upload length.")
            if size is not None and int(size) > limit + 64 * 1024:
                return failure(413, "upload_too_large", "The file exceeds the upload limit.")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        if _request.url.path == "/v1/search":
            return failure(422, "invalid_search", "Check the selection, result count and time range.")
        if _request.url.path == "/v1/references":
            return failure(422, "invalid_photo", "Choose a JPEG or PNG photo.")
        return failure(422, "invalid_request", "Check the recording, source identifier or recording start.")

    @app.exception_handler(SearchError)
    async def search_error(_request, exc):
        return failure(exc.status, exc.code, str(exc))

    @app.exception_handler(CapabilityError)
    async def unavailable(_request, exc):
        return failure(503, exc.code, str(exc))

    @app.exception_handler(psycopg.Error)
    async def db_unavailable(_request, exc):
        log.error("HTTP request could not complete against the local index", exc_info=exc)
        return failure(503, "index_unavailable", "The local recording index is unavailable.")

    @app.get("/v1/capabilities")
    def read_capabilities():
        return {"import": ingestion.worker.import_status(), "reid": ingestion.worker.reid_status(),
                "media": {"available": True}, "ranking_modes": ["similarity"]}

    @app.post("/v1/references")
    def upload_reference(response: Response, photo: UploadFile = File()):
        response.headers.update(private)
        with photo.file as stream:
            return search.upload(stream.read(PHOTO_BYTES + 1))

    @app.get("/v1/references/{reference_id}/preview")
    def preview(reference_id: UUID):
        return Response(search.preview(reference_id), media_type="image/jpeg", headers=private)

    @app.post("/v1/search")
    def find_matches(request: SearchRequest, response: Response):
        response.headers.update(private)
        return search.search(request)

    @app.get("/v1/matches/{match_id}/snapshot")
    def snapshot(match_id: UUID):
        return Response(match_content(search, match_id, video=False), media_type="image/jpeg", headers=private)

    @app.get("/v1/matches/{match_id}/excerpt")
    def playback(match_id: UUID):
        return Response(match_content(search, match_id, video=True), media_type="video/mp4", headers=private)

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the local recording ingestion and ReID search API.")
    parser.add_argument("--mode", choices=("both",), default="both",
                        help="Serve ingestion and ReID search together (the only supported mode).")
    parser.add_argument("--dsn", help="PostgreSQL connection string. Overrides REID_DATABASE_URL.")
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env(dsn=args.dsn)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(
        create_app(build_service(settings)), host="127.0.0.1", port=settings.api_port,
        proxy_headers=False, workers=1,
    )


if __name__ == "__main__":
    main()

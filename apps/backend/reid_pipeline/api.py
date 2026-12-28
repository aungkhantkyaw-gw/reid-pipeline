import argparse
from contextlib import asynccontextmanager
from datetime import datetime
from ipaddress import ip_address
import logging
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, Form, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
import psycopg
import uvicorn
from pydantic import BaseModel, Field

from .config import Settings
from .ingest import IngestionService, build_service
from .match_media import match_content
from .media import InvalidMedia, UploadTooLarge
from .ranking import GROUPS
from .references import PHOTO_BYTES, SearchError
from .search import Search, SearchRequest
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


class StreamGroup(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    members: list[str] = Field(max_length=1000)


async def _save_image(request: Request, save, field: str):
    from starlette.concurrency import run_in_threadpool
    from starlette.formparsers import MultiPartException, MultiPartParser
    from starlette.datastructures import UploadFile as FormUpload

    # Without a multipart boundary the parser fails with a KeyError, a 500.
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(400, "Choose exactly one ReID image.")
    form = None
    try:
        # Bound the complete multipart body before the parser can spool files.
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload) + len(chunk) > PHOTO_BYTES + 65536:
                raise SearchError(413, "photo_too_large", "Choose a photo up to 5 MiB.")
            payload.extend(chunk)

        async def body():
            yield bytes(payload)

        form = await MultiPartParser(request.headers, body(), max_files=2, max_fields=0).parse()
        parts = form.multi_items()
        if len(parts) != 1 or parts[0][0] != field or not isinstance(parts[0][1], FormUpload):
            raise HTTPException(400, "Choose exactly one ReID image.")
        data = await parts[0][1].read(PHOTO_BYTES + 1)
        return await run_in_threadpool(save, data)
    except (MultiPartException, ValueError) as exc:
        raise HTTPException(400, "Choose exactly one ReID image.") from exc
    finally:
        if form is not None:
            await form.close()


def create_app(ingestion: IngestionService) -> FastAPI:
    settings = ingestion.settings

    @asynccontextmanager
    async def lifespan(_app):
        ingestion.worker.start()
        search.references.thread.start()
        try:
            yield
        finally:
            search.references.stop.set()
            search.references.thread.join(timeout=6)
            ingestion.worker.close()

    app = FastAPI(title="Standalone ReID", version="1", lifespan=lifespan)
    search = Search(ingestion)
    private = {"Cache-Control": "no-store"}

    @app.middleware("http")
    async def restrict_local_access(request, call_next):
        if not local_request(request, settings):
            return failure(403, "local_access_only", "Use the service from the installation machine.")
        if request.method == "POST" and request.url.path in ("/v1/imports", "/v1/references", "/search/reid-images"):
            limit = PHOTO_BYTES if request.url.path != "/v1/imports" else settings.max_upload_bytes
            size = request.headers.get("content-length")
            if size is not None and (not size.isdecimal() or len(size) > 20):
                return failure(400, "invalid_upload", "Invalid upload length.")
            if size is not None and int(size) > limit + 64 * 1024:
                return failure(413, "upload_too_large", "The file exceeds the upload limit.")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        if _request.url.path in ("/v1/search", "/search/reid"):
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
        scene = ingestion.worker.indexer.scene is not None
        return {"import": ingestion.worker.import_status(), "reid": ingestion.worker.reid_status(),
                "media": {"available": True}, "scene": {"available": scene},
                "ranking_modes": ["similarity", "reid_first", "scene_first"] if scene else ["similarity"]}

    @app.get("/v1/stream-groups")
    def groups():
        with ingestion.database.connect() as conn:
            return conn.execute(GROUPS + " ORDER BY name").fetchall()

    @app.post("/v1/stream-groups")
    def save_group(group: StreamGroup):
        if any(not name.strip() or len(name) > 128 for name in [group.name, *group.members]):
            return failure(422, "invalid_group", "Enter a group name and valid source identifiers.")
        members = list(dict.fromkeys(m.strip() for m in group.members))
        with ingestion.database.connect() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO stream_groups (id, name) VALUES (gen_random_uuid(), %s)
                   ON CONFLICT (name) DO UPDATE SET version=stream_groups.version+1, updated_at=now()
                   RETURNING id, name""", (group.name.strip(),),
            ).fetchone()
            conn.execute("DELETE FROM stream_group_streams WHERE group_id=%s", (row["id"],))
            conn.execute("INSERT INTO stream_group_streams SELECT %s, unnest(%s::text[])", (row["id"], members))
            return {"name": row["name"], "members": members}

    @app.post("/v1/references")
    async def upload_reference(request: Request, response: Response):
        response.headers.update(private)
        return await _save_image(request, search.upload, "photo")

    @app.post("/search/reid-images")
    async def upload_image(request: Request, response: Response):
        response.headers.update(private)
        result = await _save_image(request, search.upload, "image")
        return {"id": result["reference_id"], "candidates": result["candidates"],
                **({"retry_height": result["retry_height"]} if "retry_height" in result else {})}

    @app.get("/v1/references/{reference_id}")
    @app.get("/search/reid-images/{reference_id}")
    def candidates(reference_id: UUID, response: Response):
        response.headers.update(private)
        return {"id": reference_id, "candidates": search.references.read(reference_id, "candidates")}

    @app.get("/search/reid-images/{reference_id}/image")
    @app.get("/v1/references/{reference_id}/preview")
    def preview(reference_id: UUID):
        return Response(search.preview(reference_id), media_type="image/jpeg", headers=private)

    @app.post("/v1/search")
    def find_matches(request: SearchRequest, response: Response):
        response.headers.update(private)
        return search.search(request)

    @app.post("/search/reid")
    def reid_matches(request: SearchRequest, response: Response):
        response.headers.update(private)
        return {"hits": [{"id": hit["match_id"], "stream_id": hit["source_key"], "class": hit["class"],
                          "recorded_at": hit["recorded_at"], "position": hit["offset_sec"], "score": hit["score"]}
                         for hit in search.search(request)["matches"]]}

    @app.get("/search/reid-objects/{match_id}/snapshot")
    @app.get("/v1/matches/{match_id}/snapshot")
    def snapshot(match_id: str):
        return Response(match_content(search, match_id, video=False), media_type="image/jpeg", headers=private)

    @app.get("/search/reid-objects/{match_id}/recording")
    @app.get("/v1/matches/{match_id}/excerpt")
    def playback(match_id: str):
        return FileResponse(match_content(search, match_id, video=True), media_type="video/mp4", headers=private)

    @app.post("/v1/imports", status_code=202)
    def register_import(
        file: UploadFile = File(),
        source_key: str = Form(),
        recorded_start: datetime | None = Form(default=None),
    ):
        try:
            return ingestion.accept(file.file, source_key, recorded_start, file.filename)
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

    @app.post("/v1/imports/{job_id}/retry", status_code=202)
    def retry(job_id: UUID):
        ingestion.worker.require_ready()
        result = ingestion.database.retry(job_id)
        if not result:
            return failure(409, "cannot_retry", "Only incomplete or stopped imports can be retried.")
        ingestion.worker.wake.set()
        return result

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

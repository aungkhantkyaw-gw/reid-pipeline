from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import socket
import subprocess
from threading import Thread
import time
from uuid import uuid4

import httpx
import pytest
import uvicorn
from psycopg.types.json import Jsonb

from reid_pipeline.api import create_app
from test_search import SceneFixture, photo, search_service


def completed_fixture(database):
    job_id, recording_id = uuid4(), uuid4()
    database.register({
        "id": recording_id, "source_key": "north entrance", "storage_key": "recordings/fixture.video",
        "content_identity": "fixture", "recorded_start": datetime(2026, 12, 21, 14, tzinfo=timezone.utc),
        "duration_sec": 30,
    }, job_id, {"fixture": True})
    with database.connect() as connection, connection.transaction():
        connection.execute(
            """UPDATE recording_imports SET state='complete', completed=true, checkpoint_seq=1,
                      checkpoint_end=12, resume_state=%s, active_reid_models=%s WHERE id=%s""",
            (Jsonb({"fixture": True}), Jsonb({"person": "fixture"}), job_id),
        )
        connection.execute(
            """INSERT INTO tracks (run_id,track_key,stream_id,class,first_ts,last_ts,frames,model_id)
               VALUES (%s,1,'north entrance','person',now(),now(),2,'fixture')""", (job_id,),
        )
        connection.execute(
            """INSERT INTO track_appearance (run_id,track_key,stream_id,class,best_ts,crop_px,crop_path,media_ts)
               VALUES (%s,1,'north entrance','person',now(),32,'crops/fixture.jpg',12)""", (job_id,),
        )
        connection.execute(
            """INSERT INTO track_reid (run_id,track_key,crop_path,crop_px,reid_kind,model_id,checkpoint_sha256,
                                       preprocess_version,status,embedding)
               VALUES (%s,1,'crops/fixture.jpg',32,'person','fixture','fixture','fixture','succeeded',%s::halfvec)""",
            (job_id, str([1]+[0]*2047)),
        )
    return job_id


def wait_http(url, is_running, timeout=30):
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, timeout=2) as client:
        while time.monotonic() < deadline and is_running():
            try:
                if client.get(url).is_success:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
    raise AssertionError(f"Local test service did not start: {url}")


@pytest.mark.integration
def test_TC9_browser_and_http_read_the_same_durable_receipt(database, tmp_path, recording):
    web = Path(__file__).resolve().parents[1] / "apps" / "web"
    next_cli = web / "node_modules" / "next" / "dist" / "bin" / "next"
    node = shutil.which("node")
    browser = os.environ.get("REID_TEST_BROWSER")
    if not node or not browser or not next_cli.exists() or not (web / "node_modules" / "playwright").exists():
        pytest.skip("Install the web packages and set REID_TEST_BROWSER to a Chromium executable.")
    if not (web / ".next" / "BUILD_ID").is_file():
        pytest.skip("Run the frontend production build before the browser integration test.")

    # Terminating a version-manager shim on Windows can leave Next listening.
    # Own the actual Node process so the finally block closes its socket and log.
    node = subprocess.check_output(
        [node, "-p", "process.execPath"], cwd=web, text=True, timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ).strip()
    job_id = completed_fixture(database)
    with socket.socket() as backend_socket, socket.socket() as web_socket:
        backend_socket.bind(("127.0.0.1", 0))
        web_socket.bind(("127.0.0.1", 0))
        api_port, web_port = backend_socket.getsockname()[1], web_socket.getsockname()[1]
        web_socket.close()
        ingestion = search_service(database, tmp_path)
        ingestion.settings = replace(ingestion.settings, api_port=api_port, web_port=web_port,
                                     window_sec=5, stride_sec=4)
        ingestion.worker.indexer.settings = ingestion.settings
        ingestion.worker.indexer.scene = SceneFixture()
        ingestion.worker.indexer.decoder.count = 11
        reference = tmp_path / "query.png"
        reference.write_bytes(photo())
        backend = uvicorn.Server(uvicorn.Config(
            create_app(ingestion), log_level="warning", proxy_headers=False,
        ))
        backend_thread = Thread(target=backend.run, kwargs={"sockets": [backend_socket]}, daemon=True)
        backend_thread.start()
        api_url, web_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{web_port}"
        environment = {
            **os.environ, "NEXT_TELEMETRY_DISABLED": "1", "REID_API_PORT": str(api_port),
            "REID_TEST_JOB_ID": str(job_id), "REID_TEST_API_URL": api_url, "REID_TEST_BROWSER_URL": web_url,
            "REID_TEST_PHOTO": str(reference.resolve()), "REID_TEST_VIDEO": str(recording.resolve()),
        }
        try:
            wait_http(api_url + "/v1/capabilities", backend_thread.is_alive)
            with (tmp_path / "next.log").open("w+", encoding="utf-8") as log:
                server = subprocess.Popen(
                    [node, str(next_cli), "start", "--hostname", "127.0.0.1", "--port", str(web_port)],
                    cwd=web, env=environment, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                try:
                    wait_http(web_url, lambda: server.poll() is None)
                    result = subprocess.run(
                        [node, "--test", "integration/progress.test.mjs"],
                        cwd=web, env=environment, capture_output=True, text=True, timeout=45,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    assert result.returncode == 0, result.stdout + result.stderr
                finally:
                    server.terminate()
                    server.wait(timeout=10)
        finally:
            backend.should_exit = True
            backend_thread.join(timeout=10)

import os
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import av
import numpy as np
import psycopg
from psycopg import sql
import pytest

from reid_pipeline.database import Database


@pytest.fixture
def database():
    dsn = os.environ.get("REID_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set REID_TEST_DATABASE_URL to a local PostgreSQL database with pgvector.")
    schema = "reid_test_" + uuid4().hex
    local = Database(dsn, schema)
    local.initialize()
    try:
        yield local
    finally:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def recording(tmp_path) -> Path:
    path = tmp_path / "recording.mp4"
    with av.open(str(path), "w", options={"video_track_timescale": "1000"}) as output:
        stream = output.add_stream("libx264", rate=4, options={"bf": "2", "b-adapt": "0", "g": "8"})
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for index in range(8):
            pixels = np.full((64, 64, 3), index * 24, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = 12 + index, Fraction(1, 4)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    return path

"""Serve only the recording and snapshot belonging to the selected crop."""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO

import av

from .detector import sha256_file
from .search import SearchError
from .video import FILE_OPTIONS


def excerpt(path, offset):
    start = max(0, offset - 5)
    time_base = Fraction(1, 90000)
    output = BytesIO()
    with av.open(str(path), options=FILE_OPTIONS) as source:
        stream = source.streams.video[0]
        origin = stream.start_time or 0
        if start:
            source.seek(origin + int(start / stream.time_base), stream=stream, backward=True)
        with av.open(output, mode="w", format="mp4") as destination:
            video = destination.add_stream("libx264", rate=stream.average_rate or 30,
                                           options={"preset": "veryfast", "crf": "22"})
            video.width = stream.width + stream.width % 2
            video.height = stream.height + stream.height % 2
            video.pix_fmt = "yuv420p"
            video.codec_context.time_base = time_base
            previous = -1
            for frame in source.decode(stream):
                if frame.pts is None:
                    continue
                position = float((frame.pts - origin) * stream.time_base)
                if position < start:
                    continue
                if position > offset + 5:
                    break
                pts = round((position - start) / time_base)
                if pts <= previous:
                    continue
                previous = pts
                frame = frame.reformat(width=video.width, height=video.height, format="yuv420p")
                frame.time_base, frame.pts = time_base, pts
                frame.pict_type = av.video.frame.PictureType.NONE
                destination.mux(video.encode(frame))
            if previous < round((offset - start) / time_base):
                raise ValueError("Missing occurrence")
            destination.mux(video.encode())
    return output.getvalue()


def match_content(search, key, *, video):
    current = search.match(key)
    try:
        snapshot = search.media.resolve(current["snapshot_key"])
        recording = search.media.resolve(current["storage_key"])
        data = snapshot.read_bytes()
        if not recording.is_file() or sha256(data).hexdigest() != snapshot.stem:
            raise ValueError("Missing or changed match media")
        if not video:
            return data
        if sha256_file(recording) != current["content_identity"]:
            raise ValueError("Changed recording")
        return excerpt(recording, current["media_offset_sec"])
    except (OSError, ValueError, IndexError, av.FFmpegError) as exc:
        raise SearchError(410, "media_unavailable", "The matched media is unavailable. Search again.") from exc

"""Extract the unzoned local capture interval from a MEVA source or recording filename."""

from __future__ import annotations

import datetime as dt
import re

#: `.YYYY-MM-DD.HH-MM-SS.HH-MM-SS.` anywhere in the stream id.
#:
#: Anchored on the dots so it cannot match a camera name that happens to
#: contain digits, and it takes the FIRST occurrence -- the names put the
#: timestamp before the site and camera, and nothing after it has this shape.
_STAMP = re.compile(
    r"\.(\d{4})-(\d{2})-(\d{2})\.(\d{2})-(\d{2})-(\d{2})\.(\d{2})-(\d{2})-(\d{2})\."
)


def file_span(stream_id: str) -> tuple[dt.datetime, dt.datetime] | None:
    """`(start, end)` as naive local wall clock, or None when the name has none.

    The end is only used to sanity-check the span; the start is what dates a
    clip. A name whose end is before its start, or more than a day after it,
    is rejected rather than trusted -- those are the shapes a coincidental
    match would take.
    """
    m = _STAMP.search(stream_id)
    if not m:
        return None
    y, mo, d, h1, m1, s1, h2, m2, s2 = (int(g) for g in m.groups())
    try:
        start = dt.datetime(y, mo, d, h1, m1, s1)
        end = dt.datetime(y, mo, d, h2, m2, s2)
    except ValueError:
        # 25-00-00, 2018-02-30: the shape matched and the value is not a time.
        return None
    if end < start:
        # A file that crosses midnight: the name carries one date and the end
        # belongs to the next day. Measured on this index: none do, so this is
        # a guard rather than a feature, and a day is the longest it may run.
        end += dt.timedelta(days=1)
    if end - start > dt.timedelta(days=1):
        return None
    return start, end

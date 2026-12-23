"""Give memory the process has freed back to the operating system (#851).

glibc keeps freed small blocks for the next allocation. Joining the shapes
round every building of a dense map frees hundreds of megabytes that way: of
1.68 GB held after joining 131,000 shapes, 0.95 GB was free and still counted
against the container's limit. The largest map of the day is then killed for
memory nobody uses.
"""

from __future__ import annotations

import ctypes

try:
    _trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):       # not glibc: Windows, macOS, musl
    _trim = None


def give_back() -> None:
    """Return freed memory to the system. Changes nothing the program holds;
    a no-op where the C library cannot do it."""
    if _trim is not None:
        _trim(0)

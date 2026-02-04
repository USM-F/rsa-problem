"""Capture native solver stdout/stderr and forward it to Python logging."""

from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple


def _iter_std_stream_handlers() -> List[logging.StreamHandler]:
    """Return StreamHandlers that write to sys.stdout/sys.stderr."""
    root = logging.getLogger()
    out: List[logging.StreamHandler] = []
    for h in root.handlers:
        if not isinstance(h, logging.StreamHandler):
            continue
        if getattr(h, "stream", None) in (sys.stdout, sys.stderr):
            out.append(h)
    return out


def _pump_fd_lines(
    read_fd: int, logger: logging.Logger, level: int, prefix: str
) -> None:
    """Read bytes from fd, split into lines, and log them."""
    buf = ""
    try:
        with os.fdopen(read_fd, "rb", closefd=True) as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                while True:
                    pos = buf.find("\n")
                    if pos < 0:
                        break
                    line = buf[:pos].rstrip("\r")
                    buf = buf[pos + 1 :]
                    if line:
                        logger.log(level, "%s%s", prefix, line)
    except Exception:
        logger.debug("Failed to capture solver output.", exc_info=True)

    tail = buf.strip()
    if tail:
        logger.log(level, "%s%s", prefix, tail)


@contextmanager
def capture_solver_output(
    logger: logging.Logger,
    *,
    enabled: bool,
    level: int = logging.INFO,
    prefix: str = "",
) -> Iterator[None]:
    """Capture process stdout/stderr (fd 1/2) and forward it to logger."""
    if not enabled:
        yield
        return

    handlers = _iter_std_stream_handlers()
    saved_streams: Dict[logging.StreamHandler, object] = {h: h.stream for h in handlers}

    stdout_dup = os.dup(1)
    stderr_dup = os.dup(2)
    safe_stdout = os.fdopen(os.dup(stdout_dup), "w", buffering=1, encoding="utf-8")
    safe_stderr = os.fdopen(os.dup(stderr_dup), "w", buffering=1, encoding="utf-8")

    r_fd = -1
    t: threading.Thread | None = None
    try:
        for h in handlers:
            if h.stream is sys.stderr:
                h.setStream(safe_stderr)
            else:
                h.setStream(safe_stdout)

        r_fd, w_fd = os.pipe()
        os.dup2(w_fd, 1)
        os.dup2(w_fd, 2)
        os.close(w_fd)

        t = threading.Thread(
            target=_pump_fd_lines, args=(r_fd, logger, level, prefix), daemon=True
        )
        t.start()

        yield

    finally:
        try:
            os.dup2(stdout_dup, 1)
            os.dup2(stderr_dup, 2)
        finally:
            os.close(stdout_dup)
            os.close(stderr_dup)

        for h, s in saved_streams.items():
            try:
                h.setStream(s)
            except Exception:
                logger.debug("Failed to restore handler stream.", exc_info=True)

        try:
            safe_stdout.close()
        finally:
            safe_stderr.close()

        if t is not None:
            t.join(timeout=2.0)

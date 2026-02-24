"""Capture native solver stdout/stderr and forward it to Python logging."""

from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple


def _collect_stream_handlers(logger: logging.Logger) -> List[logging.StreamHandler]:
    """Collect StreamHandlers on logger propagation chain that write to sys.stdout/sys.stderr."""
    if not isinstance(logger, logging.Logger):
        return []

    out: List[logging.StreamHandler] = []
    seen: set[int] = set()

    cur: logging.Logger | None = logger
    while cur is not None:
        for h in cur.handlers:
            if id(h) in seen:
                continue
            seen.add(id(h))
            if not isinstance(h, logging.StreamHandler):
                continue
            if getattr(h, "stream", None) in (sys.stdout, sys.stderr):
                out.append(h)

        if cur is logging.getLogger() or not bool(getattr(cur, "propagate", True)):
            break
        cur = getattr(cur, "parent", None)

    root = logging.getLogger()
    if root is not logger:
        for h in root.handlers:
            if id(h) in seen:
                continue
            seen.add(id(h))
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


_redirected_stdout = None  # type: ignore[assignment]
_redirected_stderr = None  # type: ignore[assignment]


def _redirect_python_std_streams() -> Tuple[object, object]:
    """Redirect sys.stdout/sys.stderr to current fds (1/2) to also capture Python prints."""
    global _redirected_stdout, _redirected_stderr

    old_stdout = sys.stdout
    old_stderr = sys.stderr

    # Create wrappers for the existing stdout/stderr file descriptors without
    # taking ownership of the underlying fds (closefd=False).
    redirected_stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8", closefd=False)
    redirected_stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8", closefd=False)

    sys.stdout = redirected_stdout
    sys.stderr = redirected_stderr

    _redirected_stdout = redirected_stdout
    _redirected_stderr = redirected_stderr

    return old_stdout, old_stderr


def _restore_python_std_streams(old_stdout: object, old_stderr: object) -> None:
    """Restore sys.stdout/sys.stderr."""
    global _redirected_stdout, _redirected_stderr

    # Close the temporary wrappers, but keep fds 1/2 open (closefd=False).
    tmp_stdout = _redirected_stdout
    tmp_stderr = _redirected_stderr
    _redirected_stdout = None
    _redirected_stderr = None

    sys.stdout = old_stdout
    sys.stderr = old_stderr

    if tmp_stdout is not None:
        try:
            tmp_stdout.close()
        except Exception:
            pass
    if tmp_stderr is not None:
        try:
            tmp_stderr.close()
        except Exception:
            pass


@contextmanager
def capture_solver_output(
    logger: logging.Logger,
    *,
    enabled: bool,
    level: int = logging.DEBUG,
    prefix: str = "",
) -> Iterator[None]:
    """Capture process stdout/stderr (fd 1/2) and forward it to logger."""
    if not enabled:
        yield
        return

    handlers = _collect_stream_handlers(logger)
    saved_streams: Dict[logging.StreamHandler, object] = {h: h.stream for h in handlers}

    stdout_dup = os.dup(1)
    stderr_dup = os.dup(2)
    safe_stdout = os.fdopen(os.dup(stdout_dup), "w", buffering=1, encoding="utf-8")
    safe_stderr = os.fdopen(os.dup(stderr_dup), "w", buffering=1, encoding="utf-8")

    read_fd = -1
    old_stdout: object | None = None
    old_stderr: object | None = None
    t: threading.Thread | None = None

    try:
        for h in handlers:
            h.setStream(safe_stderr if h.stream is sys.stderr else safe_stdout)

        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)

        old_stdout, old_stderr = _redirect_python_std_streams()

        t = threading.Thread(
            target=_pump_fd_lines,
            args=(read_fd, logger, level, prefix),
            daemon=True,
        )
        t.start()

        yield

    finally:
        try:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            try:
                sys.stderr.flush()
            except Exception:
                pass

            os.dup2(stdout_dup, 1)
            os.dup2(stderr_dup, 2)
        finally:
            os.close(stdout_dup)
            os.close(stderr_dup)

        if old_stdout is not None and old_stderr is not None:
            try:
                _restore_python_std_streams(old_stdout, old_stderr)
            except Exception:
                logger.debug("Failed to restore sys.stdout/sys.stderr.", exc_info=True)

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

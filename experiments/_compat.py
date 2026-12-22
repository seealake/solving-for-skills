"""Keep pure-Python checks portable without disabling training locks."""
from __future__ import annotations

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

LOCK_EX = getattr(_fcntl, 'LOCK_EX', 2)
LOCK_NB = getattr(_fcntl, 'LOCK_NB', 4)
LOCK_UN = getattr(_fcntl, 'LOCK_UN', 8)


def flock(stream, operation: int) -> None:
    if _fcntl is None:
        raise RuntimeError('This operation needs POSIX file locking. Use Linux or WSL2.')
    _fcntl.flock(stream, operation)

"""Temporarily protect borrowed views, including overlapping weight calls.

NumPy writeability is per array object: pre-existing aliases are not locked.
Callers must still refrain from mutating any input storage during a run.
"""

from contextlib import contextmanager
from threading import RLock

import numpy as np

_lock = RLock()
_borrowed = {}


def borrow_view(array):
    """Do not toggle a flag that NumPy cannot turn back on later."""
    if not array.flags.writeable:
        return array
    base = array.base
    while isinstance(base, np.ndarray) and base.flags.writeable:
        base = base.base
    if base is None:
        return array
    if not isinstance(base, np.ndarray):
        # mmap and frombuffer can normally export a writable buffer.
        # DLPack capsules and as_strided wrappers cannot.
        try:
            with memoryview(base) as buf:
                if not buf.readonly:
                    return array
        except (TypeError, BufferError, ValueError):
            pass

    # A pre-existing writable view of a read-only owner also ends up here.
    # Keep the address, layout and original flags, including for price caches.
    view = array.view()
    view.flags.writeable = False
    return view


def contiguous(value, dtype):
    """Make a borrowable array without copying ordinary contiguous inputs."""
    array = np.ascontiguousarray(value, dtype=dtype)
    if array.base is None:
        return array
    view = borrow_view(array)
    # The former copy of a writable view of a read-only owner also aligned
    # the data. Rust still needs that copy if the address is misaligned.
    if view is not array and not view.flags.aligned:
        return array.copy()
    return view


def _restore_ready():
    # A writable view cannot be restored before its borrowed owner. Retain a
    # finished view until that owner is released, even across separate calls.
    error = None
    while True:
        released = deferred = False
        for key, (array, writable, count) in list(_borrowed.items()):
            if count:
                continue
            base = array.base if writable else None
            blocked = False
            while isinstance(base, np.ndarray):
                if id(base) in _borrowed and not base.flags.writeable:
                    blocked = True
                    break
                base = base.base
            if blocked:
                deferred = True
                continue
            del _borrowed[key]
            released = True
            if writable:
                try:
                    array.flags.writeable = True
                except ValueError as exc:
                    # Even if the owner changed during the borrow, release all
                    # finished entries before reporting the restoration error.
                    error = exc
        if not (deferred and released):
            break
    if error is not None:
        raise error


@contextmanager
def readonly(arrays):
    """Restore each view's original flag after its last concurrent borrower."""
    acquired = {}
    try:
        with _lock:
            for array in arrays:
                key = id(array)
                if key in acquired:
                    continue
                if key not in _borrowed:
                    writable = array.flags.writeable
                    array.flags.writeable = False
                    _borrowed[key] = [array, writable, 0]
                _borrowed[key][2] += 1
                acquired[key] = array
        yield
    finally:
        with _lock:
            for key in reversed(acquired):
                _borrowed[key][2] -= 1
            _restore_ready()

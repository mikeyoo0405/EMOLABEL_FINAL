"""Cross-platform, no-overwrite publication and nonblocking job locks."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile

from emolabel2.intake.hashing import sha256_file


def publish_file(source, destination):
    """Expose a complete file, preserving source even on restricted Windows volumes."""
    try:
        os.link(source, destination)
    except PermissionError:
        if os.name != "nt":
            raise
        # Windows rename fails if the destination was published concurrently.
        with tempfile.TemporaryDirectory(dir=Path(destination).parent) as tmp:
            staged = Path(tmp)/"ready"
            shutil.copyfile(source, staged)
            if sha256_file(staged) != sha256_file(Path(source)):
                raise OSError("staging hash mismatch")
            os.rename(staged, destination)


@contextmanager
def try_lock(handle):
    """Yield False only on contention. Unlock on errors and on process exit."""
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            yield False
            return
    else:
        import fcntl
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
    try:
        yield True
    finally:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)

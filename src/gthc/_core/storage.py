"""Atomic file writes and resumable, disk-backed arrays for one construction."""

import hashlib
import json
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .runtime import GIB, check_cancel


@contextmanager
def cache_writer(folder):
    """Operating-system locks are released automatically when a kernel exits."""
    import errno

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                if f.tell() == 0:
                    f.write(b"0")
                    f.flush()
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError(f"Another kernel is writing {folder}.") from exc
            raise
        yield


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def atomic_npy(path, value):
    path = Path(path)
    original = getattr(value, "filename", None)
    if original and Path(original).resolve() == path.resolve():
        if hasattr(value, "flush"):
            value.flush()
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value)
    temporary.replace(path)


def cache_key(*items):
    return hashlib.sha256(json.dumps(json_safe(items), sort_keys=True).encode()).hexdigest()[:16]


def array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        a = np.asarray(array)
        digest.update(repr((a.shape, a.dtype.str)).encode())
        if not a.size:
            continue
        # Hash contiguous views directly and copy only bounded panels otherwise.
        order = "F" if a.ndim == 2 and a.strides[0] == a.itemsize else "C"
        digest.update(order.encode())
        view = a.T if order == "F" else a
        if view.flags.c_contiguous:
            digest.update(memoryview(view).cast("B"))
        else:
            rows = max(1, 2**20 // max(1, view.shape[-1] * view.itemsize))
            for first in range(0, view.shape[0], rows):
                slab = np.ascontiguousarray(view[first : first + rows])
                digest.update(memoryview(slab).cast("B"))
    return digest.hexdigest()


def disk_array(path, shape, order="C"):
    """Create an actual .npy memory map; check disk rather than reserving RAM."""
    import errno
    import shutil

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    required = math.prod(shape) * 8
    reclaimable = getattr(path.stat(), "st_blocks", 0) * 512 if path.exists() else 0
    if required + 4096 > shutil.disk_usage(path.parent).free + reclaimable:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient disk for {path}: {required / GIB:.3f} GiB required, {shutil.disk_usage(path.parent).free / GIB:.3f} GiB free",
        )
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float64, shape=shape, fortran_order=order == "F"
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def resumable_matrix(path, shape, signature, axis, order="F"):
    marker = path.with_suffix(".json")
    if marker.exists():
        try:
            meta = json.loads(marker.read_text())
            array = np.load(path, mmap_mode="r+")
            if (
                meta["signature"] == signature
                and array.shape == shape
                and array.dtype == np.float64
            ):
                done = int(meta["completed"])
                if 0 <= done <= shape[axis]:
                    return array, done
        except (OSError, ValueError, EOFError, KeyError, TypeError):
            pass
    marker.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    return disk_array(path, shape, order=order), 0


def commit_matrix(path, array, signature, completed):
    array.flush()
    atomic_json(path.with_suffix(".json"), dict(signature=signature, completed=completed))


def load_partial_projection(directory, signature, shape, points):
    try:
        state = json.loads((directory / "partial_rhs.json").read_text())
        slot = int(state["slot"])
        done = int(state["pair_count"])
        if state["signature"] == signature and slot in (0, 1) and 0 <= done <= points:
            data = np.load(directory / f"partial_rhs_{slot}.npy", mmap_mode="r")
            if data.shape == shape and data.dtype == np.float64:
                return data, done, slot
    except (OSError, ValueError, EOFError, KeyError, TypeError):
        pass
    return None, 0, 1


def save_partial_projection(directory, signature, shape, done, slot, read_rows, block):
    """Commit the inactive slot first so an interruption cannot advance progress early."""
    next_slot = 1 - slot
    path = directory / f"partial_rhs_{next_slot}.npy"
    # Sequential writes avoid mapping a second accumulator into the process.
    # The previous slot remains valid until fsync and the marker replacement.
    import errno

    nbytes = math.prod(shape) * 8
    reclaim = getattr(path.stat(), "st_blocks", 0) * 512 if path.exists() else 0
    free = shutil.disk_usage(directory).free + reclaim
    if free < nbytes + 4096:
        raise OSError(
            errno.ENOSPC,
            f"Projection checkpoint needs {nbytes / GIB:.2f} GiB, {free / GIB:.2f} GiB available.",
        )
    path.unlink(missing_ok=True)
    with path.open("xb", buffering=0) as stream:
        header = dict(
            descr=np.lib.format.dtype_to_descr(np.dtype(np.float64)),
            fortran_order=False,
            shape=tuple(shape),
        )
        np.lib.format.write_array_header_1_0(stream, header)
        for first in range(0, shape[0], block):
            check_cancel()
            last = min(first + block, shape[0])
            part = np.ascontiguousarray(read_rows(first, last), dtype=np.float64)
            if part.shape != (last - first, shape[1]):
                raise ValueError("Unexpected projection checkpoint shape.")
            part.tofile(stream)
            del part
        os.fsync(stream.fileno())
    atomic_json(
        directory / "partial_rhs.json",
        dict(signature=signature, slot=next_slot, pair_count=done),
    )
    return next_slot


def clear_partial_projection(directory):
    (directory / "partial_rhs.json").unlink(missing_ok=True)
    for slot in (0, 1):
        (directory / f"partial_rhs_{slot}.npy").unlink(missing_ok=True)


def install(src, dst):
    """Publish an immutable file locally, cheaply when the filesystem supports links."""
    if dst.is_file() and os.path.samefile(src, dst):
        return
    dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)

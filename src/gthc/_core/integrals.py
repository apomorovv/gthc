"""Selected shell-strip integrals with a PySCF fallback for the optional C kernel."""

import os
import platform
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyscf import gto, lib

from . import runtime
from .runtime import check_cancel, progress_update, say
from .storage import cache_key


@dataclass(frozen=True)
class ProductShellStrip:
    shells: tuple
    ids: np.ndarray
    i: np.ndarray
    j: np.ndarray
    capacity: int


class ProductIntegrals:
    """Only the selected AO products, grouped into bounded libcint shell slices."""

    def __init__(self, mol, pairs):
        self.mol = mol
        self.pairs = np.asarray(pairs, dtype=int)
        self.loc = mol.ao_loc_nr()
        self.strips = tuple(self.shell_strips())
        self._point_opt = None

    def shell_strips(self):
        shell_i, shell_j = np.searchsorted(self.loc[1:], self.pairs, side="right").T
        order = np.lexsort((shell_j, shell_i))
        first = 0
        while first < len(order):
            i, j = int(shell_i[order[first]]), int(shell_j[order[first]])
            last_j, last = j, first + 1
            while last < len(order):
                index = order[last]
                candidate = int(shell_j[index])
                if (
                    shell_i[index] != i
                    or candidate > last_j + 2
                    or (candidate != j and self.loc[candidate + 1] - self.loc[j] > 32)
                ):
                    break
                last_j = candidate
                last += 1
            ids = order[first:last]
            mu, nu = (self.pairs[ids] - self.loc[[i, j]]).T
            capacity = (self.loc[i + 1] - self.loc[i]) * (self.loc[last_j + 1] - self.loc[j])
            yield ProductShellStrip((i, i + 1, j, last_j + 1), ids, mu, nu, int(capacity))
            first = last

    def metric(self, out=None):
        mol = self.mol
        if out is None:
            out = np.empty((len(self.pairs), len(self.pairs)), order="F")
        name = "int2e_cart" if mol.cart else "int2e_sph"
        atm, bas, env = mol._atm, mol._bas, mol._env
        intor = gto.moleintor
        opt = intor.make_cintopt(atm, bas, env, name)
        strips = self.strips

        def row(i):
            check_cancel()
            left = strips[i]
            for right in strips[: i + 1]:
                values = intor.getints(
                    name,
                    atm,
                    bas,
                    env,
                    left.shells + right.shells,
                    ao_loc=self.loc,
                    cintopt=opt,
                )
                block = values[left.i[:, None], left.j[:, None], right.i, right.j]
                out[np.ix_(left.ids, right.ids)] = block
                if left is not right:
                    out[np.ix_(right.ids, left.ids)] = block.T

        with ThreadPoolExecutor(
            max_workers=min(runtime.CPU_THREADS, len(strips)),
            initializer=lambda: lib.num_threads(1),
        ) as pool:
            for i, _ in enumerate(pool.map(row, range(len(strips))), 1):
                progress_update(
                    "product_metric",
                    f"Product Coulomb metric shell strips={i}/{len(strips)}",
                    force=i == len(strips),
                )
        return out


FAST_METRIC = None
RECTANGLE_KERNEL = None


def compile_metric(directory):
    """Build the small wrapper against the libcint header shipped with PySCF."""
    import ctypes as ct
    import shlex
    import subprocess
    import sysconfig

    source = Path(__file__).with_name("libcint_wrapper.c").read_text()
    headers = [
        Path(lib.__file__).parent / "deps/include",
        Path(sys.prefix) / "include",
        Path(sys.prefix) / "include/libcint",
    ]
    include = next(
        (p for p in headers if (p / "cint_funcs.h").is_file() and (p / "cint.h").is_file()),
        None,
    )
    candidates = [os.environ.get("CC"), "cc", sysconfig.get_config_var("CC")]
    compiler = next(
        (shlex.split(c) for c in candidates if c and c.strip() and shutil.which(shlex.split(c)[0])),
        [],
    )
    if include is None or not compiler or shutil.which(compiler[0]) is None:
        return None
    identity = cache_key(
        source,
        (include / "cint.h").read_bytes().hex(),
        sys.platform,
        platform.machine(),
        compiler,
    )
    so = directory / f"metric_{identity}.so"
    if not so.is_file():
        src = so.with_suffix(".c")
        src.write_text(source)
        temporary = so.with_suffix(f".{os.getpid()}.so")
        try:
            subprocess.run(
                [
                    *compiler,
                    "-std=c11",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-I",
                    str(include),
                    str(src),
                    "-o",
                    str(temporary),
                ],
                check=True,
                env={
                    **os.environ,
                    "TMPDIR": str(directory.resolve()),
                    "TMP": str(directory.resolve()),
                    "TEMP": str(directory.resolve()),
                },
                capture_output=True,
                text=True,
            )
            temporary.replace(so)
        except (OSError, subprocess.CalledProcessError) as exc:
            say(f"Metric compiler unavailable. Using PySCF. {getattr(exc, 'stderr', '') or exc}")
            return None
    try:
        module = ct.CDLL(str(so))
    except OSError as exc:
        say(f"Cannot load integral kernel ({exc}). Using PySCF.")
        return None
    fn = module.metric_rows
    ptr, integer = ct.c_void_p, ct.c_int
    fn.argtypes = [
        ptr,
        ptr,
        ptr,
        integer,
        ptr,
        integer,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        integer,
        integer,
        integer,
    ]
    fn.restype = integer
    global RECTANGLE_KERNEL
    RECTANGLE_KERNEL = module.rectangle_rows
    RECTANGLE_KERNEL.argtypes = (
        [ptr, ptr, ptr, integer, ptr, integer, ptr] + [ptr] * 11 + [integer] * 4
    )
    RECTANGLE_KERNEL.restype = integer
    grid = module.potential_rows
    grid.argtypes, grid.restype = fn.argtypes, integer
    return fn, grid


def configure_integrals(folder):
    global FAST_METRIC
    native = compile_metric(folder)
    FAST_METRIC = native[0] if native else None


def shell_layout(mol, pairs):
    loc = mol.ao_loc_nr()
    shells = np.searchsorted(loc[1:], pairs, side="right")
    members = np.lexsort((shells[:, 1], shells[:, 0])).astype(np.int32)
    sorted_shells = shells[members]
    starts = np.r_[
        0,
        1 + np.flatnonzero(np.any(np.diff(sorted_shells, axis=0), axis=1)),
        len(pairs),
    ]
    groups = sorted_shells[starts[:-1]]
    ni, nj = np.diff(loc)[groups].T
    mu, nu = (pairs[members] - loc[sorted_shells]).T
    components = mu + np.diff(loc)[sorted_shells[:, 0]] * nu

    def ints(a):
        return np.ascontiguousarray(a, dtype=np.int32)

    return [ints(a) for a in (groups, np.column_stack((ni, nj)), starts, members, components)]


def native_metric(mol, pairs, fn, output=None):
    """Evaluate each occupied shell quartet once and gather the selected AO indices."""
    import ctypes as ct

    groups, ao_dim, offsets, members, components = shell_layout(mol, pairs)
    group_arrays = [
        groups,
        ao_dim.prod(axis=1, dtype=np.int32),
        offsets,
        members,
        components,
    ]
    if output is None:
        output = np.empty((len(pairs), len(pairs)), dtype=np.float64, order="F")
    name = mol._add_suffix("int2e")
    intor = gto.moleintor
    optimizer = intor.make_cintopt(mol._atm, mol._bas, mol._env, name)
    arrays = [
        np.ascontiguousarray(mol._atm, dtype=np.int32),
        np.ascontiguousarray(mol._bas, dtype=np.int32),
        np.ascontiguousarray(mol._env, dtype=np.float64),
    ]
    args = [
        ct.cast(getattr(intor.libcgto, name), ct.c_void_p),
        optimizer,
        arrays[0].ctypes.data,
        mol.natm,
        arrays[1].ctypes.data,
        mol.nbas,
        arrays[2].ctypes.data,
        *(a.ctypes.data for a in group_arrays),
        output.ctypes.data,
        len(pairs),
    ]
    tasks = list(
        range(0, len(groups), max(1, min(12, len(groups) // max(1, 4 * runtime.CPU_THREADS))))
    )
    width = tasks[1] if len(tasks) > 1 else len(groups)

    def fill(first):
        check_cancel()
        if fn(*args, first, min(first + width, len(groups))):
            raise MemoryError("libcint quartet buffer allocation failed")

    with ThreadPoolExecutor(
        max_workers=min(runtime.CPU_THREADS, len(tasks)), initializer=lambda: lib.num_threads(1)
    ) as pool:
        for i, _ in enumerate(pool.map(fill, tasks), 1):
            progress_update(
                "native_metric",
                f"Selected shell-pair batches {i}/{len(tasks)}",
                force=i == len(tasks) and len(groups) > 500,
            )
    return output


def exact_selected_matrix(mol, pairs, out=None):
    if FAST_METRIC is not None:
        return native_metric(mol, pairs, FAST_METRIC, out)
    return ProductIntegrals(mol, pairs).metric(out)

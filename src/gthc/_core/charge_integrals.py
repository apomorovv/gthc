"""Small analytic shell blocks used to constrain fragment charges."""

import ctypes as ct

import numpy as np
from pyscf import gto

from . import integrals, runtime

SUPPORT = 1e-12


class RectangularIntegrals:
    def __init__(self, mol, basis, cache, pool):
        self.mol, self.basis, self.pool = mol, basis, pool
        name = mol._add_suffix("int2e")
        self.opt = gto.moleintor.make_cintopt(mol._atm, mol._bas, mol._env, name)
        native = integrals.compile_metric(cache)
        self.fn = integrals.RECTANGLE_KERNEL if native else None
        self.args = [
            ct.cast(getattr(gto.moleintor.libcgto, name), ct.c_void_p),
            self.opt,
            mol._atm.ctypes.data,
            mol.natm,
            mol._bas.ctypes.data,
            mol.nbas,
            mol._env.ctypes.data,
        ]
        self.right = self.layout(basis.pairs)
        self.right_strips = integrals.ProductIntegrals(mol, basis.pairs).strips
        self.loc = mol.ao_loc_nr()
        self.name = name

    def layout(self, pairs):
        shells, dims, offset, members, indices = integrals.shell_layout(self.mol, pairs)
        return shells, dims.prod(axis=1, dtype=np.int32), offset, members, indices

    def matrix(self, pairs):
        out = np.empty((len(pairs), len(self.basis.pairs)))
        if self.fn is None:

            def fill(strip):
                for right in self.right_strips:
                    val = gto.moleintor.getints(
                        self.name,
                        self.mol._atm,
                        self.mol._bas,
                        self.mol._env,
                        strip.shells + right.shells,
                        ao_loc=self.loc,
                        cintopt=self.opt,
                    )
                    out[np.ix_(strip.ids, right.ids)] = val[
                        strip.i[:, None], strip.j[:, None], right.i, right.j
                    ]

            list(self.pool.map(fill, integrals.ProductIntegrals(self.mol, pairs).strips))
            return out
        left = self.layout(pairs)
        args = (
            self.args
            + [v.ctypes.data for v in (*left, *self.right, out)]
            + [out.shape[1], len(self.right[0])]
        )
        stride = max(1, min(8, len(left[0]) // (4 * runtime.CPU_THREADS)))

        def fill(first):
            if self.fn(*args, first, min(first + stride, len(left[0]))):
                raise MemoryError("libcint failed to allocate a shell-quartet buffer")

        list(self.pool.map(fill, range(0, len(left[0]), stride)))
        return out

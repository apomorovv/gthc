"""Control angular quadrature errors using local AO-product moments on each shell."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import df, dft, gto, lib
from threadpoolctl import threadpool_limits

from . import runtime
from .runtime import check_cancel, say
from .storage import array_digest, atomic_npz


def partitioned_rule(mol, radial_level, angular_level):
    """Atomic point clouds with their molecular Becke weights and radial-shell IDs."""
    grid = dft.gen_grid.Grids(mol)
    settings, radii = {}, {}
    for ia in range(mol.natm):
        label = mol.atom_symbol(ia)
        if label in settings:
            continue
        element = gto.mole._std_symbol_without_ghost(label)
        z = gto.charge(element)
        nr = dft.gen_grid._default_rad(z, radial_level)
        na = dft.gen_grid._default_ang(z, angular_level)
        settings[label] = int(nr), int(na)
        radii[label] = np.sort(grid.radi_method(nr, z, ia)[0])
    table = grid.gen_atomic_grids(mol, settings, grid.radi_method, radial_level, grid.prune)
    xyz, weights = grid.get_partition(
        mol, table, grid.radii_adjust, grid.atomic_radii, grid.becke_scheme, concat=False
    )
    shell_numbers = {}
    for label, (local_xyz, _) in table.items():
        node = radii[label]
        radius = np.linalg.norm(local_xyz, axis=1)
        shell = np.searchsorted((node[1:] + node[:-1]) * 0.5, radius)
        if not np.allclose(radius, node[shell], rtol=1e-11, atol=1e-12):
            raise ArithmeticError(f"Could not identify the radial shells of {label}.")
        shell_numbers[label] = shell.astype(np.int32)
    result = []
    for ia, (x, w) in enumerate(zip(xyz, weights)):
        label = mol.atom_symbol(ia)
        keep = w != 0
        if not np.isfinite(w).all():
            raise ArithmeticError(f"Nonfinite integration weights on atom {ia + 1}.")
        result.append((x[keep], w[keep], shell_numbers[label][keep], len(radii[label])))
    return result


def canonical_pair(i, j):
    return tuple(sorted((int(i), int(j))))


class IntegralProbes:
    """Local Gaussian products and their actual Coulomb potentials."""

    def __init__(self, mol, left, right):
        self.mol = mol
        self.left, self.right = tuple(left), tuple(right)
        self.loc = mol.ao_loc_nr()
        self.has_point_kernel = hasattr(gto.moleintor.libcgto, mol._add_suffix("int1e_grids"))
        self.components = {}
        for ao in sorted({a for pair in (*self.left, *self.right) for a in pair}):
            shell = int(np.searchsorted(self.loc[1:], ao, side="right"))
            self.components[ao] = shell, int(ao - self.loc[shell])
        self.orbitals = {}
        for ao in sorted({a for pair in self.left for a in pair}):
            shell, offset = self.components[ao]
            self.orbitals.setdefault(shell, []).append((ao, offset))
        self.potentials = {}
        for col, (a, b) in enumerate(self.right):
            i, ii = self.components[a]
            j, jj = self.components[b]
            self.potentials.setdefault((i, j), []).append((col, ii, jj))
        width = max(
            (self.loc[i + 1] - self.loc[i]) * (self.loc[j + 1] - self.loc[j])
            for i, j in self.potentials
        )
        self.batch = max(1, min(4096, 2**20 // max(1, width)))

    def values(self, coords):
        values = {}
        for shell, members in self.orbitals.items():
            block = dft.numint.eval_ao(self.mol, coords, shls_slice=(shell, shell + 1))
            for ao, offset in members:
                values[ao] = block[:, offset]
        rho = np.column_stack([values[i] * values[j] for i, j in self.left])
        return rho, self.potential_values(coords)

    def potential_values(self, coords):
        potential = np.empty((len(coords), len(self.right)))
        for (i, j), members in self.potentials.items():
            bounds = (i, i + 1, j, j + 1)
            if self.has_point_kernel:
                v = self.mol.intor("int1e_grids", grids=coords, shls_slice=bounds)
            else:
                auxiliary = gto.fakemol_for_charges(coords)
                v = df.incore.aux_e2(
                    self.mol,
                    auxiliary,
                    intor="int3c2e",
                    aosym="s1",
                    shls_slice=(*bounds, 0, auxiliary.nbas),
                ).transpose(2, 0, 1)
            for col, ii, jj in members:
                potential[:, col] = v[:, ii, jj]
        return potential


def atom_products(mol):
    """Choose tight, diffuse, valence, angular and interatomic test functions by basis data."""
    loc = mol.ao_loc_nr()
    spans = mol.aoslice_by_atom()[:, :2]
    pos = mol.atom_coords()
    occupied = np.flatnonzero(spans[:, 1] > spans[:, 0])
    if not len(occupied):
        raise ValueError("The molecule has no orbital basis functions.")
    exponent = np.asarray([np.min(mol.bas_exp(i)) for i in range(mol.nbas)])
    ell = np.asarray([mol.bas_angular(i) for i in range(mol.nbas)])
    reps = {}
    for ia in occupied:
        shells = np.arange(*spans[ia])
        extent = shells[np.argsort(exponent[shells], kind="stable")]
        angular = shells[ell[shells] == ell[shells].max()]
        picks = (extent[-1], extent[0], extent[len(extent) // 2], angular[0])
        reps[ia] = tuple(
            int(loc[s] + (ia + 2 * k) % int(loc[s + 1] - loc[s])) for k, s in enumerate(picks)
        )
    features = []
    for ia in range(mol.natm):
        nearest = occupied[
            np.argsort(np.sum((pos[occupied] - pos[ia]) ** 2, axis=1), kind="stable")
        ]
        home = ia if ia in reps else nearest[0]
        other = next((int(j) for j in nearest if j != home), home)
        t, d, v, angular = reps[home]
        _, d2, v2, l2 = reps[other]
        left = [
            (t, t),
            (d, d),
            (v, v),
            (angular, angular),
            (angular, v),
            (d, d2),
            (v2, v2),
            (l2, l2),
        ]
        right = [(v, v), (angular, d), (v2, v2)]
        features.append(
            (
                tuple(dict.fromkeys(canonical_pair(*p) for p in left)),
                tuple(dict.fromkeys(canonical_pair(*p) for p in right)),
            )
        )
    return features


def shell_moments(atom_rule, probes):
    coords, weights, shell, nrad = atom_rule
    nf = len(probes.left) * len(probes.right)
    signed = np.zeros((nrad, nf))
    norm = np.zeros(nf)
    for i in range(0, len(coords), probes.batch):
        check_cancel()
        sl = slice(i, i + probes.batch)
        rho, v = probes.values(coords[sl])
        weighted = ((weights[sl, None] * rho)[:, :, None] * v[:, None, :]).reshape(len(rho), nf)
        norm += np.abs(weighted).sum(axis=0)
        for k in range(nf):
            signed[:, k] += np.bincount(shell[sl], weights=weighted[:, k], minlength=nrad)
    return signed, norm, np.bincount(shell, minlength=nrad)


def choose_angular(shell_data, atom, scale, tolerance):
    names = ("fine", "medium_angle", "coarse_angle")
    ref = shell_data["fine"][atom][0]
    counts = np.stack([shell_data[name][atom][2] for name in names])
    errors = np.stack(
        [np.max(np.abs(shell_data[name][atom][0] - ref) / scale, axis=1) for name in names]
    )
    choice = np.zeros(len(ref), dtype=int)
    spent = 0.0
    trials = []
    for k in (1, 2):
        for j in np.flatnonzero(counts[k] < counts[0]):
            saved = counts[0, j] - counts[k, j]
            trials.append((errors[k, j] / saved, int(j), k))
    for _, j, k in sorted(trials):
        old = choice[j]
        cost = spent + errors[k, j] - errors[old, j]
        if counts[k, j] < counts[old, j] and cost <= tolerance:
            choice[j] = k
            spent = cost
    return np.asarray(names)[choice], float(spent)


def spatial_order(coords, block):
    """Bisect along the longest axis while keeping contiguous, fixed-size leaves."""

    def bisect(ids):
        if len(ids) <= block:
            return [ids]
        points = coords[ids]
        axis = np.argmax(np.ptp(points, axis=0))
        middle = (math.ceil(len(ids) / block) // 2) * block
        ids = ids[np.argsort(points[:, axis], kind="stable")]
        return bisect(ids[:middle]) + bisect(ids[middle:])

    return np.concatenate(bisect(np.arange(len(coords))))


def adaptive_quadrature(mol, tolerance, folder):
    file = folder / "quadrature.npz"
    if file.exists():
        with np.load(file) as data:
            say(f"Reuse {len(data['weights']):,} integration points")
        return file
    probes = [IntegralProbes(mol, *pattern) for pattern in atom_products(mol)]
    stats, rules = {}, {}
    for name, angle in (("fine", 5), ("medium_angle", 3), ("coarse_angle", 1)):
        rules[name] = partitioned_rule(mol, radial_level=5, angular_level=angle)

        def measure(atom):
            return shell_moments(rules[name][atom], probes[atom])

        with (
            threadpool_limits(limits=1, user_api="blas"),
            ThreadPoolExecutor(
                max_workers=min(runtime.CPU_THREADS, mol.natm, 8),
                initializer=lambda: lib.num_threads(1),
            ) as workers,
        ):
            stats[name] = list(workers.map(measure, range(mol.natm)))
        say(f"Measured the local product probes at angular level {angle}")
    coords, weights = [], []
    for atom, (_, absolute, _) in enumerate(stats["fine"]):
        scale = np.maximum(absolute, max(1e-300, np.max(absolute) * 1e-12))
        choices, _ = choose_angular(stats, atom, scale, tolerance)
        for name in np.unique(choices):
            x, w, ids, _ = rules[name][atom]
            use = choices[ids] == name
            coords.append(x[use])
            weights.append(w[use])
    fine_count = sum(len(w) for _, w, _, _ in rules["fine"])
    x, w = np.concatenate(coords), np.concatenate(weights)
    order = spatial_order(x, min(1024, len(w)))
    x, w = x[order], w[order]
    atomic_npz(file, coords=x, weights=w, fine_count=fine_count, fingerprint=array_digest(x, w))
    say(f"Adaptive quadrature uses {len(w):,} of {fine_count:,} fine-rule points")
    return file

"""Seeded analytical AO quartets. Measurements are stratified diagnostics of the saved ERIs."""

import numpy as np
from scipy.spatial.distance import cdist

from gthc._core import runtime
from gthc._core.storage import array
from gthc._core.worksets import slices


def integral_probe(mol, case, count, seed):
    x, y = array(case / "x/X.npy"), array(case / "fit/Y_corrected.npy")
    rng = np.random.default_rng(seed)
    bounds = mol.aoslice_by_atom()[:, 2:]
    active = np.flatnonzero(np.diff(bounds).ravel() > 0)
    coords = mol.atom_coords()
    dist = cdist(coords[active], coords[active])
    selected = {tuple(sorted(p)) for p in array(case / "aux/pairs.npy").tolist()}
    rows = []
    seen = set()

    def choose(a):
        return int(rng.integers(*bounds[a]))

    for stratum in ("one-center", "near charge", "near exchange", "distant charge"):
        for attempt in range(count * 60):
            if sum(r["stratum"] == stratum for r in rows) >= count:
                break
            a = int(rng.integers(len(active)))
            other = np.flatnonzero(np.arange(len(active)) != a)
            if stratum != "one-center" and not len(other):
                break
            near = other[np.argsort(dist[a, other])[: min(4, len(other))]]
            if stratum == "distant charge":
                far = other[dist[a, other] >= max(6.0, np.quantile(dist[a, other], 0.65))]
                if not len(far):
                    continue
                b = int(rng.choice(far))
            else:
                b = a if stratum == "one-center" else int(rng.choice(near))
            i, j = choose(active[a]), choose(active[b])
            if stratum == "one-center":
                p = (i, choose(active[a]))
                q = (j, choose(active[a]))
            elif stratum == "near exchange":
                p = (i, j)
                q = (i, j)
            else:
                p = (i, i)
                q = (j, j)
            p, q = sorted((tuple(sorted(p)), tuple(sorted(q))))
            if (stratum, p, q) in seen:
                continue
            seen.add((stratum, p, q))
            rows.append(
                dict(
                    stratum=stratum,
                    p=p,
                    q=q,
                    distance_bohr=float(dist[a, b]),
                    both_unselected=p not in selected and q not in selected,
                )
            )
    pairs = sorted({r[t] for r in rows for t in ("p", "q")})
    idx = {p: i for i, p in enumerate(pairs)}
    i, j = np.asarray(pairs).T
    transformed = np.zeros((len(pairs), y.shape[1]))
    for g in slices(x.shape[1], 512):
        runtime.check_cancel()
        w = x[i, g] * x[j, g]
        nz = np.any(w != 0.0, axis=1)
        if np.any(nz):
            transformed[nz] += w[nz] @ y[g]
    from gthc._core.atomic_model import load_channels

    removed, added = load_channels(case)
    loc = mol.ao_loc_nr()
    for r in rows:
        quartet = np.array(r["p"] + r["q"])
        shells = np.searchsorted(loc[1:], quartet, side="right")
        val = mol.intor_by_shell("int2e", tuple(map(int, shells)))
        exact = float(val[tuple(quartet - loc[shells])])
        approx = float(transformed[idx[r["p"]]] @ transformed[idx[r["q"]]])
        p, q = r["p"], r["q"]
        approx += float(
            added[:, p[0], p[1]] @ added[:, q[0], q[1]]
            - removed[:, p[0], p[1]] @ removed[:, q[0], q[1]]
        )
        r.update(exact_Ha=exact, thc_Ha=approx, error_Ha=approx - exact)
    stats = []
    for stratum in dict.fromkeys(r["stratum"] for r in rows):
        group = [r for r in rows if r["stratum"] == stratum]
        err = np.array([r["error_Ha"] for r in group])
        ref = np.array([r["exact_Ha"] for r in group])
        norm = np.linalg.norm(ref)
        stats.append(
            dict(
                stratum=stratum,
                n=len(group),
                rms_Ha=float(np.sqrt(np.mean(err**2))),
                max_abs_Ha=float(np.max(abs(err))),
                relative_l2=float(np.linalg.norm(err) / norm) if norm > 1e-14 else None,
            )
        )
    return dict(seed=seed, requested_per_stratum=count, samples=rows, summary=stats)

# gthc

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25437871.svg)](https://doi.org/10.5281/zenodo.25437871)

Gaussian tensor hypercontraction of electron repulsion integrals through kinetic-metric spatial selection, Coulomb-metric product compression, adaptive real-space projection, and low-rank Coulomb-response corrections.

Given a molecule and a Gaussian basis, `build_thc` returns the factors in the input AO order.

## Installation

Use Python 3.10 or newer. Install [gthc from PyPI](https://pypi.org/project/gthc/) with

```bash
python -m pip install gthc
```

For the archived version, run `python -m pip install gthc==0.1.0` or install the same release from GitHub.

```bash
python -m pip install git+https://github.com/apomorovv/gthc.git@v0.1.0
```

From a checkout of the repository, run

```bash
python -m pip install .
```

The CPU implementation uses NumPy, SciPy and PySCF. A C compiler and libcint headers enable an optional batched integral kernel. If unavailable, construction uses PySCF directly. An existing GPU-enabled JAX installation is optional. Use `execution="cpu"` to skip GPU discovery.

## First calculation

```python
from gthc import build_thc

fit = build_thc(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
    basis="cc-pvdz",
)
X, Y = fit.X, fit.Y
print(X.shape, Y.shape)
print(fit.eri(0, 0, 1, 1))  # Corrected (00|11) in Hartree
Z = fit.Z                    # Optional, computed and cached on first access
```

The geometry accepts PySCF atom strings or lists. Defaults are Angstrom, zero charge, zero spin and spherical AOs. Use `unit="Bohr"`, `charge`, `spin` (alpha minus beta electrons) and `cart=True` as needed. For custom basis sets or other PySCF options, pass a built molecular `Mole`.

```python
from pyscf import gto, scf
from gthc import build_thc, THCFactors

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
fit = build_thc(mol, threads=2)

# An example application after construction
dm = scf.hf.init_guess_by_minao(mol)
J, K = fit.get_jk(dm)
fit.save("h2.npz")
restored = THCFactors.load("h2.npz")
```

## Choice of factors?

| Attribute | Shape | Meaning |
| --- | --- | --- |
| `fit.X` | (N, R) | Unit-normalized AO values at the R selected sites |
| `fit.Y` | (R, k) | Fragment-constrained factor in k independent Coulomb directions |
| `fit.Z` | (R, R) | Dense grid interaction $YY^\mathsf{T}$ |
| `fit.A`, `fit.B` | (c, N, N) each | Removed and added AO potentials for c molecular response directions |

**Keep A and B with X and Y to reproduce the default corrected interaction.** Define the pair vector $p_{ij}=X_{i,:}\odot X_{j,:}$. In chemists' notation,

$$
(ij|kl)_{\mathrm{gthc}} = (p_{ij}Y)(p_{kl}Y)^\mathsf{T} - \sum_a A_{aij} A_{akl} + \sum_a B_{aij} B_{akl}.
$$

The first term can also be evaluated as $p_{ij} Z p_{kl}^{\mathsf{T}}$. The final two terms act in AO-pair space. Both `fit.eri(i, j, k, l)` (zero-based indices) and `fit.get_jk(dm)` include them without allocating a full Z. Use `fit.get_jk(dm, with_k=False)` to skip exchange. The density must be a real symmetric AO matrix. For a spin-summed RHF density the Fock contribution is $J-K/2$.

Set `atomic_channels=0` for a pure X/Y or X/Z interface. This retains the fragment constraints on Y and disables the final molecular response update. The default is one channel. Two channels require two independent radial choices per participating atom.

## Construction controls

| Keyword | Default | Effect |
| --- | --- | --- |
| `sites_per_ao` | 25 | Target number of spatial pivots per AO |
| `products_per_ao` | 5.0 | Target number of selected Coulomb products per AO |
| `quad_tol` | 1e-5 | Shell-moment tolerance for angular quadrature selection |
| `execution` | `"auto"` | Try FP64 JAX GPU kernels with CPU fallback, or choose `"cpu"` |
| `threads` | `None` | Cap CPU threads within the job allocation |
| `host_memory_fraction`, `gpu_memory_fraction` | 0.95, 1.0 | Fractions for workspace planning, not hard limits |
| `workdir` | `None` | Retain a checkpoint directory and memory-map X and Y |
| `verbose` | `False` | Print construction progress |

The budgets are targets. Numerical rank, screening and regional rounding determine the actual dimensions. The quadrature tolerance controls a local moment test and does not bound the final energy error.

## Larger systems and restarts

```python
fit = build_thc(mol, workdir=".gthc", threads=8, verbose=True)
print(fit.workdir)  # Subdirectory for this molecule and numerical settings
```

By default a private worker uses temporary disk space for intermediates, returns arrays in RAM and removes its scratch directory. With a work directory, rerun the same call to resume or reuse a completed fit. Keep that directory while using its memory maps. To move just the final factors, use `fit.save(...)` and `THCFactors.load(...)`. The portable archive contains X, Y, A and B. Loading it reads all four arrays into RAM.

Plan scratch space for the projection, selected Coulomb metric, grid Cholesky factor and solves. These can be much larger than the final factors. Requesting `fit.Z` allocates **8 R² bytes** even if X and Y are memory-mapped. At 50,000 sites this is about 18.6 GiB. For a smaller piece use `fit.Y[:100] @ fit.Y[:100].T`.

## Examples and tests

```bash
python examples/water.py
python examples/pyscf_jk.py
python -m pip install -e '.[test]'
python -m pytest -q
```

The [construction guide](https://github.com/apomorovv/gthc/blob/main/docs/construction.md) maps the equations to the implementation. The [benchmarks](https://github.com/apomorovv/gthc/blob/main/benchmarks/README.md) contain the molecular accuracy study and water scaling experiments. They are separate from package installation and never run on import.

## Citation

Please cite the version of gthc used in your calculations.

Andrei Pomorov. *gthc: Gaussian Tensor Hypercontraction*, version 0.1.0. Zenodo (2026). [https://doi.org/10.5281/zenodo.25437872](https://doi.org/10.5281/zenodo.25437872)

The [project DOI](https://doi.org/10.5281/zenodo.25437871) covers all releases and resolves to the latest archived version.

[Source code](https://github.com/apomorovv/gthc) · [Citation metadata](https://github.com/apomorovv/gthc/blob/main/CITATION.cff) · [Changelog](https://github.com/apomorovv/gthc/blob/main/CHANGELOG.md)

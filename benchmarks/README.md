# Optional experiments

Run these commands from the repository root after installing the package. Both studies use the same `gthc.build_thc` as the examples. The scripts, reference calculations, molecule catalog and plotting code stay outside the installed package.

## Small checks

```bash
python -m benchmarks.verify_kernels
python -m benchmarks.molecular_accuracy
python -m benchmarks.water_scaling --waters 1 2 --basis cc-pvdz
```

The kernel check uses tiny dense references for projection, a blocked solve, and J/K from Y and packed Z. The molecular command defaults to one water in cc-pVDZ. The scaling command defaults to one water in cc-pVQZ if the options are omitted. All three commands default to CPU execution and two threads.

Each study writes to `results/` unless given `--output PATH`. Use `--help` for the full set of controls. For construction alone, disable the optional ERI samples as well as molecular validation.

```bash
python -m benchmarks.molecular_accuracy --systems water_example --construction-only --samples 0
python -m benchmarks.water_scaling --waters 1 --samples 0
```

## Molecular accuracy

[The catalog](catalog.py) contains the molecular geometries, source notes, bases and expected AO counts. Select individual names with `--systems` or a full group with `--suite primary`, `--suite transfer` or `--suite all`. The full groups include expensive calculations. Use `--basis` to override the catalog basis.

```bash
python -m benchmarks.molecular_accuracy --systems water_example benzene --methods HF
python -m benchmarks.molecular_accuracy --systems water_example --methods HF PBE PBE0 MP2 B2PLYP
```

HF compares the corrected THC and analytical PySCF J/K matrices at one converged DF-RHF density. The reported HF error is the signed THC minus analytical energy at that density. The JSON record also contains the DF comparison. The catalog study uses restricted closed-shell molecules. The package accepts charged and open-shell molecular inputs independently of this benchmark.

PBE and PBE0 use the same XC grid in both calculations. The default `--ks-mode relaxed` starts both from the same HF density and checks that the occupied space stays on the same branch. Use `--ks-mode fixed` to compare only at the DF reference density. An orbital-audit or convergence failure leaves the relaxed error blank.

MP2 compares doubles energies at common orbitals using a separate correlation-fitting basis for the DF reference. Use `--pair-fraction 0.1` for a stratified pair sample or `--four-center` for the additional conventional MP2 calculation. B2PLYP adds 27% of the doubles contribution to each orbital energy functional. The status threshold for the reported energy errors is 1 kcal/mol.

## Water scaling

[The generator](geometries.py) uses a 3 Å lattice with alternating water orientations. The original spherical cc-pVQZ study has 115 AOs per water. Start with small sizes, then choose the counts, resources and scratch location appropriate for the job.

```bash
python -m benchmarks.water_scaling --waters 1 2 3 --threads 8 --execution auto --verbose
```

Spatial selection, product selection, adaptive projection, grid factorization, solve, fragment constraints and molecular response have separate timing records. `stage_sum_s` sums saved stage durations. `call_s` measures this invocation including launch or cache lookup. The sampled RSS is the sum for the driver and its live descendants. Sampling can miss short peaks and count shared pages more than once. For cold timings and memory comparisons, use a fresh output directory. Keep the same directory to resume an interrupted fit.

## Optional diagnostics and reports

Both commands sample up to 16 analytical quartets per stratum by default. A small system may have no distant centers. The residuals of the grid solve and charge constraints measure different quantities from the independent quartet errors.

Add `--benchmark-jk --repeats 3` to compare the notebook's matched Y and Z contractions. Water scaling uses orthonormalized fragment model orbitals. The molecular study uses DF-RHF orbitals. Z formation is timed separately. `--keep-z` persists the packed block triangle and can require substantial disk space. The dense `fit.Z` property is independent of this storage format.

The scripts write `water_scaling.csv` and `molecular_accuracy.csv`. The directory column points to detailed JSON records, quartet samples and optional timing results. A new invocation updates that study's summary and selected case records. Choose separate output directories to preserve different benchmark protocols.

```bash
python -m pip install -e '.[benchmarks]'
python -m benchmarks.plot --output results
```

Plotting reads the existing CSVs. At three or more distinct AO counts the scaling plot reports the unweighted log–log fit of stage time against AO count. The fitted exponent describes only those runs.

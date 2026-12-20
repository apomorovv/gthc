# Changelog

## 0.1.0

Initial release of gthc for constructing tensor hypercontractions of molecular
electron repulsion integrals in Gaussian basis sets.

- Build factors from a geometry and basis or a PySCF molecule using `build_thc`.
- Select spatial sites in a kinetic metric and compress AO products in the Coulomb metric.
- Project with adaptive quadrature and correct the analytical overlap moment.
- Enforce fragment constraints in Y and store the final molecular response separately in A and B.
- Evaluate corrected integrals and Coulomb and exchange matrices with `eri` and `get_jk`.
- Save and load X, Y, A and B together. Form the dense grid interaction Z on demand.
- Resume construction from disk checkpoints and use optional JAX GPU kernels.
- Run standalone molecular accuracy and water scaling benchmarks from a repository checkout.

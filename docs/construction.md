# From Gaussian basis functions to THC factors

The molecular and water studies share the same seven construction stages. Follow [construct](../src/gthc/_worker.py) for their call order. The implementation uses real molecular AOs in PySCF order. Atomic HF orbitals and fragment model densities are generated internally. A converged molecular SCF calculation is unnecessary.

## 1. Choose sites and construct X

[sites.py](../src/gthc/_core/sites.py) generates spherical point sets with geometrically spaced radial boundaries from $0.25/\sqrt{\alpha_{\max}}$ to $4/\sqrt{\alpha_{\min}}$ on each atom. The primitive exponents set these length scales. Local fragments keep whole neighboring atom blocks. With $a_g$ the vector of AO values on the fragment, the pivoted kernel is proportional to

$$
\sqrt{v_gv_h}(a_g^\mathsf{T}a_h)
\left[a_g^\mathsf{T}(S+T)^+ a_h\right].
$$

Here $v_g$ is a volume adjusted for overlapping atomic pools. The inverse uses eigendirections above the relative cutoff in the overlap-plus-kinetic metric. At the selected sites evaluate the full molecular AO vector and normalize it to $x_g=\chi(r_g)/\|\chi(r_g)\|_2$. Stack these columns to form X. The selection volumes do not multiply X.

## 2. Choose a Coulomb-product basis

[products.py](../src/gthc/_core/products.py) screens shell pairs using the Gaussian product attenuation $\exp[-\alpha\beta R_{AB}^2/(\alpha+\beta)]$ with the smallest exponent of each shell. The default cutoff is $10^{-7}$. Surviving products are scored using analytical Coulomb self-interactions and free-atom orbital information.

Within each region, pivoting reduces the residual Coulomb error on charge and exchange probes. The [integral kernels](../src/gthc/_core/integrals.py) assemble the selected product metric. Cholesky or a truncated eigendecomposition supplies its whitening transform W. The independent rank k can be smaller than the number of selected products.

## 3. Couple the two spaces and correct the overlap

The separate [integration grid](../src/gthc/_core/atomic_quadrature.py) connects the R sites to the selected potentials. It keeps the level-5 radial rule and compares angular levels 5, 3 and 1. [Shell moments](../src/gthc/_core/moments.py) of local AO products against probe potentials guide coarsening under a per-atom error budget. These quadrature nodes need not coincide with the columns of X.

[Projection](../src/gthc/_core/projection.py) accumulates the raw coupling to each selected potential $v_a$ in tiles,

$$
P_{ga}=\sum_q w_q [x_g^\mathsf{T}\chi(r_q)]^2 v_a(r_q).
$$

[Overlap control](../src/gthc/_core/overlap_control.py) computes $\Delta S = S - \sum_q w_q \chi(r_q)\chi(r_q)^{\mathsf{T}}$. For each atom $A$, form $M_{gA} = \sum_{i \in A} X_{ig} (\Delta S\, x_g)_i$. With $V_{Aa} = v_a(R_A)$, the corrected right-hand side is $H = (P + MV)W$. A spatially constant potential therefore has its analytical overlap moment.

## 4–5. Factor the grid metric and solve

[linear.py](../src/gthc/_core/linear.py) forms $G_{gh}=(x_g^\mathsf{T}x_h)^2$. The diagonal shift is $10^{-10}\max_g G_{gg}$. [block_solve.py](../src/gthc/_core/block_solve.py) computes $Y_0=(G+\lambda I)^{-1}H$ with triangular solves. Large cases use [tiled Cholesky](../src/gthc/_core/block_chol.py) and disk-backed column panels. The sampled residual checks the equation before applying constraints.

## 6. Constrain the fragment responses

[charge_fit.py](../src/gthc/_core/charge_fit.py) computes grid responses $U_{gf}=x_g^\mathsf{T}D_f x_g$ of fragment model densities and the analytical whitened targets T. With $L=(G+\lambda I)^{-1}U$, it stores

$$
Y=Y_0+L(U^\mathsf{T}L)^+(T-U^\mathsf{T}Y_0).
$$

This is the Y returned to users. It includes the fragment constraints even when the final molecular update is disabled.

## 7. Interpolate the molecular Coulomb response

[atomic_model.py](../src/gthc/_core/atomic_model.py) evaluates both fitted and analytical potentials for the requested model charge directions. Each set is normalized using its own small Coulomb Gram matrix. The fitted potentials give A and the analytical potentials give B. In AO-pair space the update subtracts the outer products of A and adds those of B. See [factors.py](../src/gthc/factors.py) for the index convention and contractions.

A small residual in a constrained direction checks that identity. For independent accuracy checks use sampled analytical quartets or compare J and K at a common density. Different numerical schedules can change individual coefficients of Y, especially in near-dependent directions. Compare the reconstructed interaction when testing different platforms.

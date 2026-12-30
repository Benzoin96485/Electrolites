# Iterative triples in a determinant basis

`projected_triples.ProjectedTriples` solves CISDT, CC3, CCSDT-1a,
CCSDT-1b, CCSDT-2, CCSDT-3, CCSDT-4 and CCSDT in a fixed spin sector.
It handles real molecular RHF, UHF and high-spin ROHF orbitals. All
eight models have CPU and single-GPU implementations. The intent is to
cross-check small systems, including states with unequal alpha and beta
orbital counts. [The tensor implementation](M5_CC_TRIPLES.md) is often
more economical on closed shells.

## Example

Install the `selected-ci` extra for Numba. Use CuPy for CUDA.
GPU4PySCF is needed only for a GPU SCF calculation.

```python
from pyscf import gto, scf
from electrolites.projected_triples import ProjectedTriples

mol = gto.M(atom="N 0 0 0; H .03 1.5 -1.22; H .08 -1.52 -1.21",
            unit="Bohr", basis="6-31g", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
solver = ProjectedTriples(mf, "ccsdt-4", frozen=1, device="cpu")
print(solver.estimate())
solver.conv_tol_residual = 1.e-9
solver.run()
if not solver.converged:
    raise RuntimeError(solver.history[-1])
print(solver.e_tot, solver.residual_norm)
print(solver.block(2, 1).shape)
```

Use `device="cuda"` for device iterations with the same CPU orbitals.
The default `"auto"` follows the supplied SCF object. The input checks,
frozen orbital indices, fitted integrals, ROHF conventions, DIIS and
Newton options are shared with [CCSDTQ](M5_CCSDTQ.md). Methods use
lowercase or uppercase names as above, with a hyphen before the order.
The requested order is immutable. Inspect `.converged` before using
`.e_tot` or restarting from `.amplitudes`.

The packed amplitudes omit the reference. Their signs are coefficients
of excited determinants, including the fermion phase. `block(a,b)`
indexes the alpha and beta string ranks with $1\leq a+b\leq3$.
`strings(spin, rank)` gives the associated occupation masks.
`residual(t)` returns the correlation energy and unpreconditioned
residual at any trial vector. `jacobian_action(x, amplitudes=t)` returns
their directional derivatives. These derivatives are with respect to
amplitudes. This module does not compute molecular forces.

## Projection

Write $H_N=H-E_\mathrm{HF}=F_N+V$, with $F_N$ the normal-ordered
one-body operator and $V$ the fluctuation potential. Define

$$
G(S)=e^{-S}H_N e^S |0\rangle,\qquad
G_{12}=G(T_1+T_2),\qquad G_{123}=G(T_1+T_2+T_3).
$$

The CC energy and rank-one and rank-two rows use $G_{123}$ except
for CCSDT-1a, where they use $G_{12}+H_N T_3|0\rangle$.
In the table, take only the rank-three projection of each expression.
The last column acts on the reference. $\hat H=e^{-T_1}H_Ne^{T_1}$.

| Method | Triples source | Linear term |
|---|---|---|
| CCSDT-1a, -1b | $[V,T_2]\lvert 0\rangle$ | $[F_N,T_3]$ |
| CCSDT-2 | $e^{-T_2}Ve^{T_2}\lvert 0\rangle$ | $[F_N,T_3]$ |
| CCSDT-3 | $G_{12}$ | $[F_N,T_3]$ |
| CCSDT-4 | $G_{12}$ | $[H_N,T_3]$ |
| CC3 | $[\hat H,T_2]\lvert 0\rangle$ | $[F_N,T_3]$ |
| CCSDT | $G_{123}$ | included |

CC3 extracts the odd part in $T_2$ from $G(T_1+T_2)$ and
$G(T_1-T_2)$. A two-body operator can lower excitation rank by at
most two, so no third power of $T_2$ can contribute. CCSDT-2 retains
the term quadratic in $T_2$. The sparse normal-ordered Fock action
is subtracted before transforming $V$, including the couplings
between even and odd ranks for noncanonical spin orbitals. CCSDT-4
keeps the **bare** Hamiltonian for the term linear in $T_3$.
$T_3 H_N|0\rangle$ has rank above three.

See [Koch et al. (1997), Eqs. 87–89 and following paragraph](https://trygvehelgaker.no/Publications/JChemPhys_106_01808_1997.pdf#page=8)
for CC3 and the two CCSDT-1 variants,
[Paul et al. (2021), Sec. 2](https://doi.org/10.1021/acs.jctc.0c00686),
[Noga et al. (1987)](https://doi.org/10.1016/0009-2614%2887%2987107-5)
for CCSDT-2 and -3, and [Schnabel et al. (2021), Sec. III](https://arxiv.org/pdf/2107.00103#page=4)
for CCSDT-4. The open-shell implementation uses the stated
spin-orbital equations, including a nonzero occupied–virtual Fock
block when supplied by ROHF.

CISDT uses intermediate normalization. For $c=(1,C_1,C_2,C_3)$ it
sets $E_c=(H_N c)_0$ and $R_\mu=(H_N c)_\mu-E_c c_\mu$ for excited
determinants. Its response includes both $-E_c x_\mu$ and
$-(H_N x)_0 c_\mu$. The iterative root usually connects to the reference.
It need not be the lowest root in a near-degeneracy, and a state
orthogonal to the chosen reference cannot use this normalization.
Truncated CI lacks size extensivity.

See [CC3 and CCSDT-n derivatives](M6_APPROX_GRAD.md) and
[CISDT and CCSDT derivatives](M6_PROJECTED_GRAD.md) for analytic
nuclear gradients and relaxed dipoles.

## Resources and checks

For CC, keeping the ket through rank five suffices for exact projection
through rank three, including derivatives. The common layout reserves
these rows even for CISDT. The host builds the MO integrals, strings
and one-spin links. On CUDA the action of $H_N$, operator products,
amplitudes and residuals stay on device. DIIS and Newton use small
projected systems on the host. `estimate()` reports storage in MB for
the actual spin sector and order, including additional sources and
sparse Fock tables. It is a planning estimate. Leave room for library
workspaces and allocator overhead. Determinant counts grow quickly.

[The tests](../tests/test_projected_triples.py) compare arbitrary vectors
against full CI-space actions, independently exponentiated cluster
operators and direct commutators. They cover H₆, H₆⁺, NH₂ and a
noncanonical ROHF example with $\max|F_{ov}|>0.01$ Eh. Each projected
residual and energy agrees to $4\times10^{-13}$ Eh in those tests.
Central differences check the Jacobian at $2\times10^{-10}$ Eh.
Separate solves check the tensor code with conventional and fitted
integrals, and diagonalization checks the root and eigenvector of CISDT.
The device tests compare all eight models for RHF, UHF and ROHF, with
bounds of $2\times10^{-11}$ Eh on converged energy differences and
$2\times10^{-12}$ Eh on differences in individual trial-vector actions.

[The archive](../benchmarks/data/cc_triples_orca7.json) contains
ORCA 7.0.0 AUTOCI results with exact integrals, cc-pVDZ and one frozen
core pair. [The benchmark](../benchmarks/projected_triples.py) runs
all 32 combinations on triplet CH₂, doublet NH₂ and RHF and UHF water.
24 have matching native references. The largest absolute difference on
an A100-SXM4-80GB was $1.52\times10^{-10}$ Eh, rounded up.
The archive has no CCSDT-1b values and no RHF CCSDT-1 through -4.
The two water spin representations agree within $1.8\times10^{-13}$
Eh for all eight methods.

| UHF NH₂ | Total energy on A100 (Eh) | Difference from ORCA (Eh) |
|---|---:|---:|
| CISDT | −55.727516541192 | −8.86e−11 |
| CC3 | −55.732590425309 | −9.88e−11 |
| CCSDT-1a | −55.732586446075 | −1.52e−10 |
| CCSDT-1b | −55.732586198624 | unavailable |
| CCSDT-2 | −55.732429995704 | −1.50e−10 |
| CCSDT-3 | −55.732434340475 | −1.42e−10 |
| CCSDT-4 | −55.732970795833 | −1.43e−10 |
| CCSDT | −55.732901369275 | −8.80e−11 |

For NH₂ the layout has 116,188 independent amplitudes and 4,635,605
ket rows. CPU and CUDA agree within $6\times10^{-14}$ Eh for CISDT
and CCSDT-4. The calculation uses the same HF input for both devices.
The comparison excludes SCF and integral generation on the GPU.

```bash
python -m pytest -q -rs tests/test_projected_triples.py tests/test_cc_triples.py
python -m benchmarks.projected_triples --cases nh2_uhf --methods cisdt ccsdt-4
python -m benchmarks.projected_triples --gpu
```

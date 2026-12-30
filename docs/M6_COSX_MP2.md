# D02 RI-MP2 with a RIJCOSX reference

The CPU implementation in `electrolites.cosx_mp2` differentiates the
canonical energy on a converged real molecular RHF or UHF reference.
It constructs its own orbital response matrix, relaxed density and
three-center gradients. The [original GPU implementation](M6_COSX.md)
uses GPU4PySCF and `electrolites.dfmp2_grad`. The two implementations
share the method and grid definition but use different contractions and
response solvers.

```python
from pyscf import gto
from electrolites.cosx import cosx
from electrolites.cosx_mp2 import cosx_mp2

mol = gto.M(atom='O .01 .02 .03; H .8 0 .6; H -.7 .01 .6', basis='6-31g')
mf = cosx(mol.RHF(), level=0, final_level=1,
          fit_ovlp='variational', relative_tol=True)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
pt = cosx_mp2(mf, 'def2-svp-ri', frozen=1)
print(pt.e_tot, pt.e_os, pt.e_ss, pt.gradient, pt.residual)

# Change only exchange. The Coulomb and correlation fits stay fixed.
exact = mol.RHF().density_fit('def2-universal-jfit', only_dfj=True)
exact.run(conv_tol=1e-12, conv_tol_grad=1e-8)
control = cosx_mp2(exact, 'def2-svp-ri', frozen=1)
```

The first argument selects the CPU backend and reference. `frozen` counts
the lowest-energy occupied orbitals in **each spin**, independently of the
input MO order. `with_grad=False` returns just the energy components.
With gradients enabled, `dm1` is the relaxed total AO density, shaped
`(2, nao, nao)` with one channel per spin. `gradient` is the total nuclear
derivative in Eh/bohr, including the reference and nuclear repulsion.
`condition` measures the orbital-response condition number and `residual`
is the maximum antisymmetric orbital derivative after solving.

## Stationary energy and contraction conventions

[Lee and Head-Gordon (2018)](https://doi.org/10.1021/acs.jctc.8b00731),
Eqs. (6)–(16), specify the Hylleraas functional, occupied and virtual
densities and RI factors. Eqs. (17)–(23) give the orbital variation.
Here the unregularized real spin-orbital functional is evaluated on
**HF** orbitals. A separate HF stationarity constraint below supplies
the response. Neither orbital optimization nor a regularizer is applied.
[The COSX audit](M6_COSX_AUDIT.md) gives the source and derivation of the
exchange operator. The following derivation includes the reference-specific
terms needed for this combination.

For each spin channel let $B_{iaP}=(ia|P)$, $M_{PQ}=(P|Q)$,
$W=BM^{-1}$ and $V_{ia,jb}=\sum_P B_{iaP}W_{jbP}$ with active occupied
$i,j$ and virtual $a,b$. The denominators here have the occupied energies
first, $\delta_{iajb}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b<0$.
Use $v=V$ for the single opposite-spin block and
$v_{iajb}=V_{ia,jb}-V_{ib,ja}$ for each same-spin block. Then
$t=v/\delta$ and the energies are $\sum vt$ and $\frac14\sum vt$
respectively. The occupied density contribution is
$P_{ik}=-c\sum_{ajb}t_{iajb}t_{kajb}$ and the virtual one is
$P_{ac}=c\sum_{ijb}t_{iajb}t_{icjb}$. Here $c=1$ for opposite spin
and $1/2$ for same spin. The opposite-spin second channel gets the
transposed pair contraction.

For each channel accumulate
$\Gamma_{iaP}=2\sum_{jb} t_{iajb} W_{jbP}$. This is the **full**
real derivative with respect to the raw three-center integral, including
the two occurrences of the fit. The metric derivative coefficient is
$-\frac12\sum_{\sigma ia} W_{iaP}\Gamma_{iaQ}$, contracted against
symmetric $dM$. These two coefficients suffice for explicit differentiation
with a moving orbital and auxiliary basis. `int3c2e_ip1`, `int3c2e_ip2`
and `int2c2e_ip1` supply the center derivatives with the appropriate
transposes and signs.

## Orbital response

For $dC_\sigma=C_\sigma U_\sigma$ the derivative at fixed AO tensors
has two contributions to the orbital matrix $Y$ from $\Gamma$,

$$
Y_{pi}=\sum_{aQ} B_{paQ}\Gamma_{iaQ},\qquad
Y_{pa}=\sum_{iQ} B_{ipQ}\Gamma_{iaQ}.
$$

The reference occupancy matrix $f_\sigma$ has entries 0 and 1. Write
$\bar P_\sigma=C_\sigma P_\sigma C_\sigma^T$,
$G_\sigma[\bar P]=J[\bar P_\alpha+\bar P_\beta]-K[\bar P_\sigma]$,
and let $\epsilon$ denote the diagonal canonical energies. The orbital
coefficient excluding the stationary reference itself is

$$
L_\sigma=Y_\sigma+2\epsilon_\sigma P_\sigma
       +2C_\sigma^T G_\sigma[\bar P] C_\sigma f_\sigma .
$$

For a frozen $f$ and active occupied $i$, add the symmetric elements
$P_{fi}=P_{if}=-(Y_{fi}-Y_{if})/[2(\epsilon_f-\epsilon_i)]$.
The occupied-occupied response to $G$ cancels in this difference.
Next form $L$ and solve for the symmetric occupied-virtual addition
$Z_{ai}=Z_{ia}$ from

$$
(\epsilon_a-\epsilon_i)Z_{ai}
+[C^T G[C Z C^T] C]_{ai}
=-\tfrac12(L_{ai}-L_{ia}).
$$

Each UHF trial includes both spins. The RHF solver uses the spin-symmetric
subspace. The solver builds the matrix by applying the response operator
to blocks of unit vectors, checks self-adjointness and diagonalizes it.
The final $P$ includes $Z$. Recomputing $L-L^T$ checks every rotation,
including frozen and same-occupation blocks. The relaxed density is
$D_\sigma+\bar P_\sigma$ with $D_\sigma=C_\sigma f_\sigma C_\sigma^T$.

## Explicit nuclear derivative

In addition to the correlation integral coefficients above, contract
$dh$ against $\sum_\sigma(D_\sigma+\bar P_\sigma)$. The overlap term
is $-\langle dS,\sum_\sigma C_\sigma(\epsilon_\sigma f_\sigma+
L_\sigma/2)C_\sigma^T\rangle$ by differentiated orthonormality.

Use a separate RI-J fit with $D=\sum D_\sigma$, $p=\sum\bar P_\sigma$,
$v(d)=M_J^{-1} B_J^T d$. Its three-center derivative coefficient is
$(D+p)\otimes v(D)+D\otimes v(p)$ and its metric coefficient is
$-\frac12v(D)v(D)^T-v(p)v(D)^T$. The exchange derivative is

$$
-\tfrac12\sum_\sigma d_R
\left[T(D_\sigma+\bar P_\sigma)-T(\bar P_\sigma)\right],
\qquad T(d)=\mathrm{tr}(d K[d]).
$$

All densities in this expression are held fixed. The identity uses
self-adjointness, so the raw one-sided operator is excluded. The CPU
solver uses direct libcint COSX on the final SCF grid, or four-center
integrals when `only_dfj=True`. The GPU solver independently uses
polarization through `jk_energy_per_atom`. The CPU and GPU implementations
include the grid motion, partition weights and overlap-fit derivative.

## Checks on CPU and A100

```bash
python -m pytest -q tests/test_cosx_mp2.py
python -m benchmarks.cosx_mp2 response --gpu
python -m benchmarks.cosx_mp2 archive --molecules h2o nh2
```

`response` works without `--gpu`. The water example above and NH₂
`N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50` in angstrom use 6-31G,
the variational fit, levels 0→1, and the same J and MP2 bases as the example.
The two FD columns are absolute errors for the first atom z derivative
in Eh/bohr at displacements 0.001 and 0.0005 bohr. The GPU column compares
all Cartesian components of the analytic gradients. The field check
perturbs the electronic Hamiltonian by $\pm 2\times10^{-5} z$ in atomic
units and compares the derivative of the fully recomputed energy with
the relaxed density contraction.

| reference | frozen | total Eh | FD 1 | FD 2 | GPU max | field |
|---|---:|---:|---:|---:|---:|---:|
| H₂O RHF | 0 | −76.10919782047 | 7.37e−8 | 1.86e−8 | 8.89e−10 | 3.19e−9 |
| H₂O RHF | 1 | −76.10815804520 | 7.37e−8 | 1.86e−8 | 8.86e−10 | 2.31e−9 |
| NH₂ UHF | 0 | −55.61940333502 | 6.15e−8 | 1.44e−8 | 4.15e−9 | 1.16e−7 |
| NH₂ UHF | 1 | −55.61835021015 | 6.04e−8 | 2.06e−8 | 4.22e−9 | 1.47e−8 |

The independent PySCF 2.13 DFMP2/DFUMP2 opposite- and same-spin energies
on the same canonical orbitals agree within 7e−17 Eh. The GPU components
from independent SCFs agree within 3.4e−11 Eh. The largest spin-trace,
translation and orbital stationarity errors are 7.2e−15, 1.5e−14 Eh/bohr
and 3.1e−16 respectively. The response condition numbers are 59.5 and
217.5. Tests also cover exact K, disabled fitting, the default symmetric
fit, nonstandard MO order and the restricted limit of UHF.

### Exchange perturbation at fixed RI bases

Use the geometries in `benchmarks/data/cosx_orca7.json`, def2-SVP,
unfrozen RI-MP2 and each program's own four-center exchange baseline.
Entries are changes in total energy / max absolute gradient component,
in µEh / µEh per bohr. The level numbers group controls, without
implying identical grids. The older GPU benchmark uses level 7 for
the reference and therefore has different differences.

| molecule | level | ORCA 7.0.0 DEFGRID | CPU symmetric | CPU variational |
|---|---:|---:|---:|---:|
| H₂O | 2 | −12.664 / 107.36 | +0.00743 / 1.65 | +0.00744 / 1.65 |
| H₂O | 3 | −0.098 / 21.12 | −0.51946 / 5.04 | −0.51946 / 5.04 |
| NH₂ | 2 | −0.026 / 28.09 | +1.20030 / 6.62 | +1.20031 / 6.62 |
| NH₂ | 3 | −0.080 / 14.11 | +0.14118 / 2.24 | +0.14118 / 2.24 |

The change from the symmetric to the variational fit on our grids is
small at these levels. It cannot account for the whole spread in this
comparison. See [ORCA derivative controls](M6_COSX_ORCA7.md) for direct
tests of the external reference against its own energies.

## Limits

The CPU implementation stores the RI tensors, pair amplitudes and a dense
occupied-virtual Hessian. `blocksize` bounds simultaneous response trials.
A workspace estimate is checked against `mf.max_memory` before allocation.
This is a small-molecule implementation. Both spins need active occupied
and virtual orbitals. The code rejects fractional occupations, truncated
AO spaces, noncanonical references, gaps below 1e−7 Eh at the Fermi or
frozen boundary, ill-conditioned RI metrics and near-singular response
matrices. A nonsingular stationary point need not be an HF minimum.
No DFT orbital response, solvent response, spin-orbit coupling, custom
nuclear core-Hamiltonian derivative or periodic extension is included
in this CPU path. Finite-field tests use energy-only calls. The original
GPU UKS test concerns a plain PT2 correction on a hybrid reference.

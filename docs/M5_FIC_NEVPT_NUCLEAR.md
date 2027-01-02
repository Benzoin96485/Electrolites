# Analytic nuclear gradients of FIC-NEVPT3, 4(SD) and X(SD)

For one isolated spin root, differentiate the same finite-order energy
returned by [`fic_nevpt`](M5_FIC_NEVPT.md). The [orbital and CASCI
adjoints](M5_FIC_NEVPT_RELAX.md) are shared with static one- and
two-electron properties. No displaced geometries are used by the solver.

```python
from electrolites.fic_nevpt import fic_nevpt

# mc is a tightly converged PySCF single-state CASSCF object.
r = fic_nevpt(mc, order=5, nfrozen=1, backend="cpu")
p = r.properties().relaxed("casscf", mc=mc)
gradient = p.nuclear_gradient()                         # (natm, 3)
terms = p.nuclear_gradient(by_order=True, components=True)
correlation = terms["total"][2:].sum(axis=0)
```

The host arrays are **energy gradients** in hartree/bohr, in input atom
order. Negate for forces. `by_order=True` prepends an axis of length
`order + 1`. Index zero includes the reference and nuclear repulsion,
index one vanishes, and each subsequent index differentiates a single
correlation increment. This includes derivatives of the optional
`renormalize=True` series. `components=True` gives `one_body`, `two_body`,
`pulay`, `nuclear` and their sum `total`.

Choose `relaxed("rhf", mc=mc)` for a CASCI calculation following
canonical closed-shell RHF subspaces. Retain the chosen RHF subspaces
when building the CASCI reference. An additional core rotation that
mixes a frozen orbital with the correlated core changes that choice.
Use `"casscf"` for the fully optimized orbitals of one stationary state,
including spin-pure open shells. In this case a partial `nfrozen` split
must follow the selected-state canonical inactive Fock projector. The
frozen orbitals are excluded from the post-CAS correlation treatment.
Their basis motion, reference energy and the response of the selected
projector still enter the gradient. Freezing orbitals in the reference
CASSCF optimization is unsupported. With
[`"sa-casscf"`](M5_FIC_NEVPT_STATE_AVERAGE.md) the orbital equations
and partial frozen-core projector follow the fixed-weight ensemble.
The fixed-subspace `"casci"` option
for static properties has no prescribed transport to a different basis
and rejects nuclear gradients.

## Differentiation in a moving orthonormal frame

For each order use $d$ and $\Gamma$ from the static derivative in the
complete real MO basis $C$, including the frozen orbitals. Write $h$ for
the one-electron Hamiltonian and $g_{pqrs}=(pq|rs)$ in that basis.
In a fixed orthonormal frame,

$$
\delta E_{\rm el}=\sum_{pq}d_{pq}\delta h_{pq}
 +\tfrac12\sum_{pqrs}\Gamma_{pqrs}\delta g_{pqrs}.
$$

$\Gamma$ is the energy derivative symmetrized over the eight ERI
permutations. All ordered indices are summed. For an infinitesimal frame
change $C'=CU$, the two slots of $h$ and four slots of $g$ therefore
contribute $2\sum_{pq}W_{pq}U_{pq}$ with

$$
 W_{pq}=\sum_j h_{pj}d_{qj}+\sum_{jkl}g_{pjkl}\Gamma_{qjkl}.
$$

This uses the **relaxed** coefficients of both integrals, including
the response of the contracted metric and Dyall partition. After the
orbital adjoint, the energy is invariant to an arbitrary skew rotation
of the complete frame. The implementation checks $2(W-W^T)$ at every
order before symmetrization. Differentiating $C^T S C=I$ then fixes
the required symmetric part of $U$ to $-C^T S' C/2$. In the AO basis,

$$
 E'_k=(Cd_k C^T):h'_{\rm AO}
 +\tfrac12(C^{\otimes4}\Gamma_k):g'_{\rm AO}
 -(C\,\mathrm{sym}(W_k)\,C^T):S'
 +\delta_{k0} E'_{\rm nuc}.
$$

Here $:$ denotes the full elementwise sum. The overlap term accounts
for the change of the orthonormal frame. The AO operators themselves
also change. [PySCF's RHF integral derivative
routines](https://pyscf.org/_modules/pyscf/grad/rhf.html) supply the
kinetic and attraction basis terms, explicit attraction-centre
derivative, overlap row derivative and nuclear repulsion. Both overlap
slots contribute equally. Libcint `int2e_ip1` differentiates the first
AO with respect to the electron position. Restrict that slot to atom
$A$, reverse the sign for a centre displacement and multiply by
$4/2$ for the four equivalent slots and energy convention.

[Park, pp. 9–10, Eqs. (21)–(27)](https://arxiv.org/pdf/1907.10180#page=9)
treats the orbital, CI, orthogonality and pseudocanonical constraints
for NEVPT2. [Nishimoto, Eqs. (25), (88)](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/60c743b5567dfef0e1ec4178/original/analytic-first-order-derivatives-of-partially-contracted-n-electron-valence-state-second-order-perturbation-theory-pc-nevpt2.pdf#page=9)
separates the AO integral and overlap derivatives from the orbital and
CI response and gives their adjoint contraction for PC-NEVPT2. These
are second-order checks. The extension above differentiates the
implemented higher-order [energy recursion and response](M5_FIC_NEVPT_RELAX.md#derivation).
No matching ORCA analytic gradient is assumed.

## Applicability

Use an unchanged molecular reference with a complete real orbital
basis, point nuclei and the field-free all-electron nonrelativistic
Hamiltonian. Use exact Coulomb integrals or the [common density
fit](M5_FIC_NEVPT_RI.md), which replaces the four-centre derivative
contraction above. External potentials, relativistic decoupling,
solvent and variable state weights are
outside this calculation. The code checks the geometry, basis, core
Hamiltonian and nuclear energy, including when the response is cached.
It cannot infer geometry derivatives of user-defined operators that
happen to vanish at the central geometry.

All [small-space, root and rank checks](M5_FIC_NEVPT_RELAX.md#same-spin-resolvent-and-safeguards)
apply. Converge orbital and CI residuals tightly. Near singular orbital
Hessians, root changes, a rank cutoff crossing or a vanishing selection
gap invalidate this local derivative. The code neither switches roots
nor applies a denominator shift. A derivative of a truncated series
does not establish convergence of that series.

The analytic AO integral derivatives are host Libcint calculations
blocked by atom for the first ERI slot. The cached overlap multiplier
uses the same host MO integrals as the orbital adjoint. `backend="gpu"`
also puts the AO density transformations and electronic gradient
contractions on the selected CuPy device. Full order-resolved pair
densities remain in memory, within the existing small-system response
estimate. CPU and GPU return NumPy arrays.

## Geometry checks

```sh
python -m benchmarks.fic_nevpt_nuclear
python -m benchmarks.fic_nevpt_nuclear --backend gpu
python -m pytest -sv tests/test_fic_nevpt_nuclear.py tests/test_fic_nevpt_pulay.py
```

Each check uses STO-3G and a reproducible unit displacement in $3N$
dimensions. The two central differences use $h=0.002$ and $h/2$ bohr.
The last column compares $(4D_{h/2}-D_h)/3$ with the analytic directional
derivative. Numbers are maximum errors over **individual orders**
including zero, in hartree/bohr. A star marks `renormalize=True`.
The first two rows use a second formulation at all displaced points.
It builds the contracted columns in full determinant space, reselects
their rank by SVD and extracts the energy coefficients by 32 complex
coupling solves. Other rows recompute the FIC series on the CPU.

| System, CAS(e,o) | Reference | Frozen | Highest order | Rank | $h$ | $h/2$ | Extrapolated |
|---|---|---:|---:|---:|---:|---:|---:|
| BeH₂ (2,2) | RHF | 1 | 7* | 57 | 6.20e-8 | 1.55e-8 | 8.90e-12 |
| BeH₂ (2,2) | CASSCF | 1 | 6 | 57 | 5.96e-8 | 1.49e-8 | 2.25e-12 |
| H₂O (4,3) | RHF, second singlet | 1 | 3 | 54 | 7.08e-7 | 1.77e-7 | 1.31e-11 |
| NH₂ (3,3) | CASSCF, doublet | 1 | 4* | 95 | 1.01e-7 | 2.53e-8 | 3.42e-11 |
| H₂O (4,3) | CASSCF | 2 | 4 | 34 | 1.49e-7 | 3.72e-8 | 1.62e-11 |
| BeH₂ (2,2) | RHF | 0 | 4 | 124 | 6.20e-8 | 1.55e-8 | 6.68e-13 |
| BeH₂ (2,2) | CASSCF | 2 | 3* | 12 | 5.96e-8 | 1.49e-8 | 2.70e-12 |

All geometries were solved again, including the canonical core split
when present. The orbital stationary points were polished with PySCF's
CASSCF gradient with respect to orbital rotation and a separate dense CAS
eigensolve. The physical state overlap uses the cross-geometry AO metric
and all occupied orbitals. The minimum absolute overlap exceeded 0.9999346.
Spin and retained rank were checked. Across all orders the largest
translational and torque residuals were $1.0\times10^{-14}$ hartree/bohr
and $3.0\times10^{-13}$ hartree. Zero-order gradients on the CASSCF
cases agreed with the separate PySCF CASSCF analytic gradient to
$1.1\times10^{-14}$ hartree/bohr.

A separate BeH₂ (2,2) CASSCF control checks all nine Cartesian components
through order five with one frozen orbital and renormalization. It
differences ordinary AO integrals at the two step sizes. To isolate
the overlap term, hold the central $h_{\rm AO}$ and $g_{\rm AO}$ fixed
and separately differentiate the integral transformation with
$C_\pm=C(C^TS_\pm C)^{-1/2}$. The extrapolated maximum errors were
$8.0\times10^{-12}$ for `one_body`, $4.0\times10^{-12}$ for `two_body`,
$1.8\times10^{-11}$ for `pulay` and $4.4\times10^{-13}$ hartree/bohr
for `nuclear`. Repeating the calculation after a general rigid rotation
and translation gave component errors below $8\times10^{-15}$
hartree/bohr for both orbital choices. A full-active H₂ case checks
the zero external-space limit. The separated Li₂ test confirms
rejection of a degenerate partial frozen-core split.

On an NVIDIA A100-SXM4 40 GB the seven `--backend gpu` runs agreed
with the CPU for every component and increment to
$1.5\times10^{-14}$ hartree/bohr. Their largest two-step extrapolation
error was $3.43\times10^{-11}$ hartree/bohr. Tests also inspect the
device arrays passed to the AO contraction.

The same two-step geometry check on RHF water CAS(4,4), `nfrozen=2`
through order five gave ranks 25 and 30 at cutoffs $10^{-4}$ and
$10^{-6}$. Both derivatives agreed to $1.1\times10^{-12}$ hartree/bohr
with their respective energy differences. On tilted LiH CAS(2,2),
`nfrozen=1` through order four, adding one Li $d$ shell of exponent
0.4 to STO-3G gave maximum errors below $3\times10^{-12}$ for both
spherical and Cartesian AOs. These are separate basis sets.

## Displaced ORCA 7.0.0 energies

The archived [eight ORCA calculations](../benchmarks/data/fic_nevpt_nuclear_orca7.json)
provide an independent **energy** control for one Cartesian component.
The [benchmark](../benchmarks/fic_nevpt_nuclear_orca.py) builds the
central singlet CASSCF(2,2) from RHF in PySCF, without transferring
orbitals between programs. It uses CH₂/STO-3G at C(0,0,0.1),
H(0,1.9,−0.9), H(0,−1.8,−1.0) in bohr. Change the first H $y$ coordinate
by $\pm0.008$ and $\pm0.004$ bohr and solve anew at every point. Compare
to [`CIType FIC-NEVPTX(SD)` and `NEVPTOrder 7`](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fic-nevptx-sd)
with renormalization omitted.

```sh
python -m benchmarks.fic_nevpt_nuclear_orca --resolve
python -m benchmarks.fic_nevpt_nuclear_orca --backend gpu
# Optional, with ORCA 7.0.0 on PATH and a new scratch directory
python -m benchmarks.fic_nevpt_nuclear_orca --run "$SCRATCH/ch2-geometry"
python -m benchmarks.fic_nevpt_nuclear_orca --collect "$SCRATCH/ch2-geometry"
```

`--collect` writes JSON to standard output. It checks input, version,
normal completion, CI and final orbital convergence, core treatment,
renormalization convention and the actual list of energies from zero to
seven. ORCA 7.0.0 prints `FIC-NEVPT5(SD)` in the correlation-treatment
header for this job. The seven-order request, `E(  7)R` and cumulative
`NEVPT  7(SD)` line are present, and the seventh-order total agrees with
`FINAL SINGLE POINT ENERGY` within listing precision. The header label
alone does not identify the highest energy order.

| Frozen orbitals | Analytic total | Error at 0.008 | Error at 0.004 | Extrapolated total error | Largest extrapolated order error |
|---|---:|---:|---:|---:|---:|
| 0 | 0.0147531770033 | 6.755e-6 | 1.689e-6 | 6.68e-11 | 1.01e-7 |
| 1 | 0.0147159866588 | 6.755e-6 | 1.689e-6 | 5.42e-11 | 1.23e-7 |

All values are in hartree/bohr. The total uses the 12-decimal final energy.
The 9-decimal individual terms have a worst-case extrapolation roundoff
of $(4/0.004+1/0.008)\,0.5\times10^{-9}/3=1.875\times10^{-7}$
hartree/bohr. `--resolve` independently solves all eight displaced
calculations on the CPU. Rounding the local order terms to nine decimals
reproduced **all 64** listed numbers. Unrounded displaced local energies
differed by at most $4.81\times10^{-10}$ hartree per order and
$5.83\times10^{-11}$ hartree in the final energy. Before rounding, local
energy differences gave errors below $1.34\times10^{-11}$ hartree/bohr
after extrapolation. These data attribute the larger order errors to
printing precision.

Convergence needs a separate check. [ORCA's two-step CASSCF
criteria](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
allow the energy change or orbital gradient to terminate the iteration.
With `ETol 1e-13` and `GTol 1e-9` the four unfrozen displaced calculations
stopped with $\Vert g\Vert$ between $9.49\times10^{-8}$ and
$1.40\times10^{-7}$. The archived points use `ETol 1e-20` and require
the observed final norm to meet `GTol 1e-9`. The largest accepted value
was $7.78\times10^{-10}$. Even at this setting an additional
**undisplaced** ORCA control reached the energy criterion with
$\Vert g\Vert=3.09\times10^{-8}$. No ORCA central point enters the
difference. These convergence settings describe this benchmark only.

# Static CC3 and CCSD polarizability with relaxed orbitals

[cc3_relaxed](../electrolites/cc3_relaxed.py) computes the analytic second
derivative of the CC3 or CCSD energy in a static electric field, with the field
in the Hartree-Fock equations. It also gives the relaxed dipole. References are
RHF and UHF, with or without frozen orbitals, on CPU and CUDA. The
[fixed-orbital response](M3_CC3_RESPONSE.md) keeps the field-free orbitals.

## Usage

```python
from pyscf import gto, scf
from electrolites.cc3_relaxed import polarizability, dipole
from electrolites.cc3_response import CC3

mol = gto.M(atom='O 0 0 -.06990253; H 0 .75753211 .51843474; H 0 -.75753211 .51843474',
            basis='aug-cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = polarizability(mf, 'cc3', frozen=1)      # or 'ccsd'. device='gpu' for CUDA
print(r['alpha'], r['isotropic'], r['dipole'], r['scf_alpha'])

cc = CC3(mf, frozen=1)                       # reuse one ground state
print(dipole(cc), polarizability(cc)['alpha'], cc.polarizability()['alpha'])
```

All values are in atomic units. `frozen`, `auxbasis`, `device` and the
tolerances are those of `CC3`. `z_tol` is the tolerance of the
coupled-perturbed Hartree-Fock equations. `scf_alpha` is the Hartree-Fock
polarizability.

## Equations

**Energy in a field.** Let $H(\varepsilon)=H+\sum_x\varepsilon_xX_x$ with
$X=\mathbf r$ for electrons. The orbitals solve the Hartree-Fock equations of
$H(\varepsilon)$. Their Fock operator $F(\varepsilon)$ contains the field, so the
fluctuation potential $U=H(\varepsilon)-F(\varepsilon)$ contains no one-electron
field. The CC3 equations keep their field-free form with $F(\varepsilon)$ and
$U(\varepsilon)$:

$$\langle\mu_3|[F(\varepsilon),T_3]+[\hat U(\varepsilon),T_2]|0\rangle=0 .$$

The fixed-orbital equations contain $[\hat X,T_3]+\tfrac12[[\hat X,T_2],T_2]$
instead, because there $X$ is not part of $F$. Here these terms become
$[F^x,T_3]$:

- $F^x$ is the full first-order Fock matrix, with the induced Coulomb and
  exchange potential.
- It has no occupied-virtual block, by the perturbed Hartree-Fock condition. The
  double commutator $[[F,T_2],T_2]$ needs that block to reach the triples and is
  zero. $T_1$ dressing of $F$ in the triples equation also acts only
  through that block and is absent.
- The remaining $T_1$-dressed field terms of the fixed-orbital case are part of the
  rotation of the orbitals.

**Orbitals.** $C(\varepsilon)=Ce^{K}$ with antisymmetric $K$. With $n$ the
occupation matrix and $G[P]$ the Coulomb and exchange potential of a density,
all in the basis of the field-free orbitals,

$$P^x=[K^x,n],\qquad f^x=X+G[P^x]+[e,K^x],$$

$$P^{xy}=[K^{xy},n]+\tfrac12[K^x,[K^y,n]]+\tfrac12[K^y,[K^x,n]],$$

$$f^{xy}=G[P^{xy}]+[g^x,K^y]+[g^y,K^x]+[e,K^{xy}]
+\tfrac12[[e,K^x],K^y]+\tfrac12[[e,K^y],K^x],\qquad g^x=X+G[P^x].$$

The factors of the two-electron integrals, $(pq|rs)=\sum_PB^P_{pq}B^P_{rs}$,
change in the same way:

$$B^x=[B,K^x],\qquad
B^{xy}=[B,K^{xy}]+\tfrac12[[B,K^x],K^y]+\tfrac12[[B,K^y],K^x].$$

The blocks of $K$ are fixed as follows.

| Block | Condition |
|---|---|
| occupied-virtual | $f^x_{ai}=f^{xy}_{ai}=0$: coupled-perturbed Hartree-Fock |
| frozen-active, equal occupation | $f_{cq}=0$, so $K^x_{cq}=-g^x_{cq}/(e_c-e_q)$, and likewise in second order |
| active-active, equal occupation | $K=0$ |

The second row defines the frozen space: the frozen orbitals are the lowest
canonical orbitals of the SCF in the field. The sums over intermediate orbitals
in $[B,K]$ include the frozen ones. In the third row any choice
gives the same energy, because the equations are invariant to these rotations.
$K=0$ leaves nondiagonal $f^x_{ij}$ and $f^x_{ab}$, which enter the
singles, doubles and triples equations. Degenerate active orbitals need
no special treatment.

**Energy derivatives.** Let $p(\varepsilon)=(f_{ij},f_{ab},B)$ over active
orbitals, $R(p,t)$ the residuals and $L=E_\mathrm{corr}(p,t)+\lambda R(p,t)$.
With $\lambda J=-\partial E/\partial t$ and
$J\,t^x=-(\partial R/\partial p)\,p^x$,

$$\mu_x=\mu^\mathrm{HF}_x-\frac{\partial L}{\partial p}\,p^x,$$

$$\alpha_{xy}=\alpha^\mathrm{HF}_{xy}
-D^2L\big[(p^x,t^x),(p^y,t^y)\big]-\frac{\partial L}{\partial p}\,p^{xy}.$$

$D^2L$ is the mixed second derivative. The second-order amplitudes are not
needed, since $L$ is stationary in $t$. $\alpha^\mathrm{HF}$ is
$-\mathrm{tr}(XP^y)$, summed over spin. The implementation solves the six
second-order Hartree-Fock equations. A Z-vector would replace them by one
equation and give the same number. The cost is dominated by the three
amplitude responses and the six second derivatives.

The [program class](../electrolites/_cc3_graph.py) of the fixed-orbital response
evaluates all derivatives from the same list of contractions. The integrals
have first and mixed second-order parts here. No step sizes enter.

**Frequency.** There is no frequency argument. With dynamic orbitals, $K(\omega)$
has poles at the excitation energies $\Omega$ of time-dependent Hartree-Fock,
which are not CC3 excitation energies. The bilinear terms
contain products of $K^x(-\omega)$ and $K^y(\omega)$, and each factor has poles at
$\pm\Omega$. The result would have double poles there, next to
the poles of the CC3 Jacobian. An exact linear response function has simple poles
at the excitation energies only, so neither residues nor values near
these frequencies have a meaning. Use `CC3.polarizability(freq)` with fixed
orbitals.

## Range and cost

One set of full-space factors, three first-order copies, the perturbed $ov^3$
integrals and four copies of $T_3$ are kept in addition to the ground state. A
`MemoryError` before the response reports a shortage. Ladder integrals of the
perturbed orbitals are rebuilt in batches.

Times on one A100 (80 GB) of a shared node, frozen core, after the SCF:

| Molecule, basis | Occupied, virtual | CC3 ground state | $\alpha$, relaxed | $\alpha(0)$, fixed orbitals |
|---|---|---|---|---|
| H₂O, aug-cc-pVDZ | 4, 36 | 1 s | 5 s | 4 s |
| H₂O, aug-cc-pVTZ | 4, 87 | 2 s | 12 s | 6 s |
| NH₂, aug-cc-pVTZ (UHF) | 4 and 3, 87 and 88 | 2 s | 17 s | 9 s |
| N₂, aug-cc-pVTZ | 5, 85 | 2 s | 15 s | 10 s |

On 8 CPU threads H₂O/aug-cc-pVDZ took 6, 52 and 39 s. The relaxed times include
the multipliers. The fixed-orbital run reused them.

## Validation

[Tests](../tests/test_cc3_relaxed.py). Finite differences use the SCF solved in
the field and two steps, extrapolated.

| Check | Largest deviation (a.u.) |
|---|---|
| Against differences of the relaxed dipole, steps 0.002 and 0.004, all elements: H₆ and H₂O/6-31G with a frozen core (RHF), H₅ and H₂O⁺/6-31G with a frozen core (UHF), CC3 and CCSD | 1.4e-7 |
| The same with steps 0.004 and 0.008 | 2.3e-6, for H₅ larger by a factor of 17 |
| Against second differences of the energy, steps 0.004 and 0.008, all elements, the same systems | 1.1e-6 |
| Relaxed dipole against energy differences, steps 0.004 and 0.008 | 6e-8 |
| Energies of an independent implementation (`IterativeCC`) in an oblique field, same systems | < 2e-5 |
| CC3 dipole against the [gradient code](M6_APPROX_GRAD.md), H₂O⁺/STO-3G, frozen core | < 1e-8 |
| CCSD against `cc_polarizability.relaxed_polarizability` (energy differences) | < 1e-5 |
| Two electrons, singlet and triplet, 6-31G, against full CI: $\alpha$ and dipole | < 1e-8 |
| Frozen virtual orbitals, and different fitting sets for SCF and CC, against dipole differences | < 1e-6 |
| RHF against UHF, H₆ | < 1e-8 |
| LiH rotated | < 1e-7 |
| H₄ and H₂ at 9000 Å: $\alpha$ additive | < 1e-6 |
| CUDA against CPU | < 1e-7 |

The correlation energy is not stationary in the orbitals. Its error is linear in
the SCF gradient, and the energy differences need gradients near $10^{-11}$. With
$10^{-9}$ they were wrong by up to $3\times10^{-5}$ for H₅.

**ORCA 7.0.0**, `AUTOCI`, `Density Relaxed`, cc-pVDZ, all electrons correlated.
SCF, CC and response tolerances are 1e-10
([data](../benchmarks/data/cc3_relaxed.json)).

| Molecule, method | $xx$, $yy$, $zz$, here | Largest deviation from ORCA, all elements of $\alpha$ | Dipole | Hartree-Fock $\alpha$ |
|---|---|---|---|---|
| H₂O, CCSD | 3.1372016, 7.0200892, 5.2590558 | 1.1e-7 | 3e-10 | 1.1e-7 |
| H₂O, CC3 | 3.1487620, 7.0548760, 5.2883030 | 1.1e-7 | 1e-9 | 1.1e-7 |
| CO, CC3 | 8.1895966, 8.1895966, 12.5930171 | 1.0e-7 | 9e-9 | 0.9e-7 |
| NH₂ (UHF), CCSD | 5.1160554, 9.2249064, 7.3521078 | 1.1e-7 | 3e-9 | 1.2e-7 |
| NH₂ (UHF), CC3 | 5.1130966, 9.2642506, 7.3938552 | 1.2e-7 | 3e-9 | 1.2e-7 |

Total energies agree within 1e-9 Eh.

The Hartree-Fock tensors alone differ by nearly the same amount. The cause was
not investigated. ORCA
refused analytic second derivatives with a frozen core, so the frozen-core
tensors were checked by finite differences only.

**Effect of relaxation**, frozen core, isotropic values:

| Molecule, basis | SCF | CCSD fixed | CCSD relaxed | CC3 fixed | CC3 relaxed |
|---|---|---|---|---|---|
| H₂O, aug-cc-pVDZ | 8.158 | 9.247 | 8.997 | 9.180 | 9.192 |
| H₂O, aug-cc-pVTZ | 8.445 | 9.505 | 9.264 | 9.498 | 9.515 |
| NH₂, aug-cc-pVTZ | 11.018 | 11.931 | 11.733 | 11.951 | 11.932 |
| N₂, aug-cc-pVTZ | 11.538 | 11.657 | 11.630 | 11.812 | 11.790 |

In these cases relaxation changes CC3 by about 0.02 a.u. or less and CCSD by up to 0.25.

```sh
python -m pytest -q tests/test_cc3_relaxed.py
python -m benchmarks.cc3_relaxed --orca
python -m benchmarks.cc3_relaxed --time water --basis aug-cc-pvtz --gpu
```

## Limits

- Static electric dipole fields only. No frequencies, excited states,
  hyperpolarizabilities or nuclear derivatives.
- Canonical, converged, real RHF or UHF references of molecules in vacuum. No
  ROHF, DFT orbitals, solvent or scalar-relativistic (X2C) Hamiltonians.
  Effective core potentials were not tested.
- Occupied orbitals must lie below the virtual ones. Frozen and active
  orbitals of equal occupation must differ by more than $10^{-4}$ hartree.
- The response diverges where the Hartree-Fock solution becomes unstable. SCF
  stability is not checked.
- The factors for all orbitals must reproduce those of the ground state.
  Otherwise a `RuntimeError` is raised.

## Sources

- H. Koch, O. Christiansen, P. Jørgensen, A. M. Sanchez de Merás, T. Helgaker,
  J. Chem. Phys. 106, 1808 (1997), [doi:10.1063/1.473322](https://doi.org/10.1063/1.473322):
  CC3 equations.
- O. Christiansen, A. Halkier, H. Koch, P. Jørgensen, T. Helgaker, J. Chem. Phys.
  108, 2801 (1998), [doi:10.1063/1.475671](https://doi.org/10.1063/1.475671):
  the fixed-orbital partitioning used for comparison.
- The orbital derivatives above were derived here from the exponential
  parametrization and checked numerically.

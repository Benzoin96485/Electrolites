# ROHF for one configuration state function (CSF-ROHF)

`electrolites.csf_rohf` optimizes the orbitals of a single CSF with any spin
coupling, for example two antiferromagnetically coupled high-spin centres. It
uses exact or density-fitted integrals from PySCF or GPU4PySCF and has analytic
gradients and an orbital stability analysis. The method is that of Leyser da
Costa Gouveia, Maganas and Neese [1]. The averaged variants (CAHF, SAHF) are in
[M1_ROHF_VARIANTS.md](M1_ROHF_VARIANTS.md).

## Usage

```python
from pyscf import gto, scf
from electrolites import csf_rohf as cr

mol = gto.M(atom='N 0 0 0; N 0 0 2.2', basis='def2-svp', spin=6, verbose=0)
mf = scf.ROHF(mol).run()                                # high spin, supplies integrals
c = cr.fragment_orbitals(mf, [(0, 3), (1, 3)])          # (atoms, open orbitals)

r = cr.scf(mf, '+++---', mo_coeff=c)                    # two quartets, S = 0
print(r['e_tot'], r['spin'], r['spin_correlation'][0, 3])
print(cr.stability(mf, r)['stable'])                    # False: saddle point
print(cr.gradient(mf, r))                               # Hartree/Bohr
```

A CSF is a string of `+` and `-`, or a list of 1 and −1. Every sign adds one electron and raises or
lowers the total spin by 1/2. The open orbitals must have the same order. `2`
and `0` mark orbitals of this window that go to the closed and the virtual
space, as in ORCA's `ROHF_Ref`.

`mf` can have another multiplicity than the CSF. Its number of electrons counts.
`r` has the keys of `average_scf` and `csf`, `spin`, `spin_correlation`
($\langle s_t\cdot s_u\rangle$) and `spin_population` (unpaired spin of each open
orbital at $M=S$).

**Starting orbitals decide the result.** The coefficients say how the shells are
coupled, not which orbitals form them. `fragment_orbitals` rotates the open
orbitals of a high-spin ROHF. Each fragment takes those with the largest Löwdin
population on its atoms. For orbitals of one centre in different shells
(such as `++-+--`), set the order by hand.

**Optimizer.** `update='rotate'` (default) uses the orbital rotations of
`rohf_variants` and goes to the nearest stationary point. This can be a saddle
point, so call `stability`. `update='trah'` minimizes with the trust-region code of
[M1_TRAH_SCF.md](M1_TRAH_SCF.md) and leaves saddle points. The minimum of an
open-shell singlet of an excited state can have broken spatial symmetry.
`update='diagonalize'` did not converge for stretched N2 and HNO.

## Energy

For a CSF with singly occupied orbitals $t,u$,

$$
E=E_\mathrm{closed}+\sum_t f_{tt}+\sum_{t<u}\left[(tt|uu)
+\left(\langle E_{tu}E_{ut}\rangle-1\right)(tu|ut)\right],
$$

with $f$ the closed-shell Fock operator [1]. The spin-exchange operator gives

$$
\langle E_{tu}E_{ut}\rangle-1=-\tfrac12-2\langle s_t\cdot s_u\rangle .
$$

The expectation values follow from the genealogical path without determinants.
Let $T$ be the spin of the electrons before $u$ and $T'$ the spin after it. Then

$$
\langle T\cdot s_u\rangle=\tfrac12\left[T'(T'+1)-T(T+1)-\tfrac34\right],\qquad
\langle s_t\cdot s_u\rangle=\frac{\langle s_t\cdot T\rangle\langle T\cdot s_u\rangle}{T(T+1)} .
$$

The second equation is the projection theorem: within the multiplet $T$, $s_t$ is
proportional to $T$. Electrons added later do not change the value, because
$s_t\cdot s_u$ is a scalar in the space of the earlier ones. The recursion uses rational numbers.

Each run of equal signs is coupled to its highest spin. All its orbitals then have
the same coefficients, and it forms one shell. In the convention of
`rohf_variants` (Zerner, ORCA) the shells have $A_{IJ}=1$, $B_{II}=2$ and

$$
B_{IJ}=2\left(1-\langle E_{tu}E_{ut}\rangle\right)=1+4\langle s_t\cdot s_u\rangle .
$$

One Coulomb and one exchange matrix per shell are needed in each iteration.
`ci_vector` gives the CSF as determinants in the order of `pyscf.fci`, from
products of Clebsch-Gordan coefficients. It is a check and a possible CI start. It
is not used in the SCF, and its size limits it to about 14 electrons.

## Gradient and stability

The energy is variational in the orbitals and the coefficients are constants. With
$F_I=n_Ih+\sum_J(a_{IJ}J_J-b_{IJ}K_J)$ and the shell densities $D_I$,

$$
\frac{dE}{dx}=\sum_I n_I\mathrm{tr}(h^xD_I)
+\tfrac12\sum_{IJ}\mathrm{tr}\,D_I(a_{IJ}J^x_J-b_{IJ}K^x_J)
-\mathrm{tr}(S^xW),\qquad
W=\tfrac12\sum_I\left(PF_ID_I+D_IF_IP\right),\quad P=\sum_JD_J .
$$

$W$ keeps the elements of $F_I$ between different orbitals of one shell. They
are zero only if the orbitals diagonalize $F_I$. `gradient` also works for all
results of `average_scf` (CAHF, SAHF, given coefficients). On the GPU the quadratic
forms $a$ and $b$ are diagonalized, with one derivative-integral pass for each
nonzero eigenvalue.

`stability` returns the lowest eigenvalues of $\partial^2E/\partial X^2$ for real
rotations $e^X$ between different shells.

## Validation

`tests/test_csf_rohf.py`:

| Check | Agreement |
|---|---|
| $\langle s_t\cdot s_u\rangle$ against the two-particle density of the determinant expansion, all CSFs of 1 to 6 electrons | 1e-12 |
| spin of the first k electrons for every k, orthonormal CSFs | 1e-12 |
| eight coefficient matrices of Tables 1 and 2 of [1] | 1e-12 |
| energy against the CASCI expectation value of the determinants, five CSFs, exact and fitted integrals | 1e-9 Eh |
| `++` against ROHF: energy, gradient | 1e-9 Eh, 1e-7 Eh/Bohr |
| N···N at 30 Å, S = 0, against two atoms | 1e-8 Eh |
| `+++---` and `++++++` with the same orbitals: difference from exchange integrals | 1e-10 Eh |
| derivative along a random rotation, two step sizes | 1e-6 Eh |
| Hessian product against second differences | 2e-4 relative |
| gradient against finite differences, two step sizes, extrapolated: exact, fitted, ECP, sfX2C-1e, CAHF | 3e-7 Eh/Bohr |
| GPU against CPU, exact and fitted: energy, gradient, Hessian eigenvalues | 1e-8 Eh, 1e-6 Eh/Bohr, 1e-5 Eh |

## Comparison with ORCA 7.0.0

`benchmarks/csf_rohf.py` repeats the comparison from stored data (`ROHF_Case User_CSF`,
def2-SVP). The ORCA orbitals are the start here, so both programs describe the
same stationary point. The set has N2, H3, HNO, CH2, CH, CN⁻, CO, HCN,
HeH2 at stretched or model geometries and Cr2 (`++++++------`), 23 cases with three of
them RI-JK.

* **Coefficients** agree to the six printed digits.
* **Energies** agree within 3.3e-9 Eh for all 23 cases.
* **Saddle points.** In ten of the 23 cases the stationary point has a negative
  Hessian eigenvalue (−0.001 to −0.19 Eh), and `trah` finds a lower energy.
  ORCA has no second-order ROHF check (it prints that TRAH is not implemented for ROHF).
* **Gradients** agree within 6e-7 Eh/Bohr in 13 of 20 cases. In the other seven, ORCA's
  analytic gradient is wrong by 4e-4 to 4e-3 Eh/Bohr:

  | HNO, `+++-`, exact integrals | N, z | O, z |
  |---|---|---|
  | ORCA analytic | −0.028198 | 0.029335 |
  | ORCA energies, difference with 0.005 Bohr | −0.029820 | 0.030963 |
  | here | −0.029820 | 0.030963 |

  The cause is the energy-weighted density. ORCA's numbers follow within
  2e-6 Eh/Bohr if the elements of $F_I$ between different orbitals of a
  shell are left out of $W$ (column `dg(diag)`), so that only orbital energies enter. The
  error appears when the final orbitals of a shell with two or more orbitals do not
  diagonalize $F_I$. It is not specific to CSF-ROHF: the high-spin ROHF gradient
  of the HeH2 triplet has it too, with 4e-4 Eh/Bohr. There, ORCA's own `NumGrad` agrees with
  PySCF and with this module within 3e-7 Eh/Bohr.
* For H3, which has no closed orbital, ORCA stops in the gradient step with a BLAS error.

## Limits

* Hartree-Fock only, real orbitals, molecules, no implicit solvent or point charges.
* One CSF with singly occupied open orbitals. The ionic CSFs that stabilize
  antiferromagnetic states are missing, so the energy order of spin states is often
  wrong [1]. Use the orbitals for a CASCI or perturbation theory.
* The gradient with X2C works on the CPU only.
* No second derivatives and no response properties.
* The transition-metal complexes of [1] were not repeated. The largest system tested is Cr2 with twelve open orbitals. Timings were not measured.

## Sources

1. Leyser da Costa Gouveia, Maganas, Neese, J. Phys. Chem. A 128, 5041 (2024), [10.1021/acs.jpca.4c00688](https://doi.org/10.1021/acs.jpca.4c00688), section 2.1 and Tables 1 and 2
2. Edwards, Zerner, Theor. Chim. Acta 72, 347 (1987), [10.1007/BF01192227](https://doi.org/10.1007/BF01192227), cited by [1] for the energy expression, not read
3. Pauncz, Spin Eigenfunctions, Springer (1979), cited by [1] for the genealogical construction, not read
4. Kollmar, Int. J. Quantum Chem. 62, 617 (1997), the orbital rotations, see [M1_ROHF_VARIANTS.md](M1_ROHF_VARIANTS.md)
5. ORCA 7.0 manual, section 3.1.1

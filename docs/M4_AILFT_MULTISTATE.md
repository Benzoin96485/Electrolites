# Ligand-field theory from multistate second-order Hamiltonians

[M4_AILFT.md](M4_AILFT.md) puts state-specific NEVPT2 energies on the diagonal
of the CASCI eigenbasis. Here a one-, two- or three-shell Hamiltonian is
fitted to an effective Hamiltonian with couplings between the CASCI roots:
QD-NEVPT2, or DCD-CAS(2). The code is
[ailft_multistate.py](../electrolites/ailft_multistate.py). The
diagonal method is unchanged.

## Usage

```python
from pyscf import gto, scf
from electrolites.ailft import ailft
from electrolites.ailft_multistate import multistate

mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
            basis='def2-svp', spin=2)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
r = ailft(mf, 2)                              # orbitals, CASSCF fit
q = multistate(mf, r)                         # QD-NEVPT2
d = multistate(mf, r, model='dcd-cas2')       # DCD-CAS(2)
print(q.fit.v, q.fit.racah, q.fit.energy_rms) # as r.casscf, hartree
print(q.diagonal.racah)                       # without the couplings
print(q.energies, q.splitting)
```

| Argument | Meaning |
|---|---|
| `r` | One-shell result of `ailft`. Its orbitals, spins and $F^0$ are kept |
| `model='qd-nevpt2'` | Options `contraction='sc'` (default) or `'fic'`, `nfrozen`. `backend='gpu'` is possible |
| `model='dcd-cas2'` | Options `order` of the bias correction (default 1, 0 is off), `difference_dedicated`, `nfrozen`. Host only |
| `roots` | Your own CASCI vectors, `{S: columns over determinants}`, in the active orbitals of `r` |

`heff` holds the effective Hamiltonian in the CASCI roots, and `hamiltonian` the
matrix that enters the fit. `to_spin_functions` and `ailft.fit` accept matrices
from another source.

## Fitted and scalar-relativistic integrals

Use the same reference in both calls. A PySCF density fit selects the
auxiliary basis for both the bare CAS and the multistate calculation.
The scalar X2C setting replaces the one-electron core Hamiltonian,
leaving the electron repulsion operator unchanged.

```python
mf = scf.ROHF(mol).sfx2c1e().density_fit('weigend').newton().run(conv_tol=1.e-11)
r = ailft(mf, 2, spins=(0., 1.), conv_tol=1.e-10, conv_tol_grad=1.e-6)
q = multistate(mf, r)
d = multistate(mf, r, model='dcd-cas2')
```

The helper verifies the inactive energy, active one-electron matrix
and all active repulsion integrals before solving. With an empty core,
the last check can detect a mismatch invisible to the first two.
This check covers the CAS subspace. The user must preserve the same
reference also in the external space. The host reuses the CAS fit
for DCD-CAS(2) and both contractions of QD-NEVPT2. A device QD solve
shares a GPU factorization of the same auxiliary basis across all roots
and checks its active integrals against the CPU values. Use standard
Coulomb-metric fits on the GPU. Custom three-index arrays and modified
auxiliary metrics are outside this device implementation.

[The small-matrix controls](../benchmarks/ailft_integrals.py) assemble
the dense AO repulsion tensor directly as $B V^{-1} B^T$ using raw
three-center integrals $B$ and the two-center Coulomb matrix $V$.
A separate generalized Dirac diagonalization projects the positive
energy states onto their large components and orthonormalizes the
projection symmetrically in the overlap metric. Both arrays feed the
conventional four-index paths, keeping the root and fitting equations
unchanged. With a short Ti/H basis, a distorted ligand field and
25 roots, maximum absolute differences in the matrices over spin
functions were $1.27\times10^{-12}$ hartree for fitting alone and
$2.46\times10^{-11}$ hartree for scalar X2C with or without fitting.
These are checks of integral handling. They do not establish
invariance of QD-NEVPT2 at degeneracies.

For the distorted VF₃ geometry above, STO-3G and Weigend auxiliary
functions, the optimized two-spin X2C fit gave the following results.
The last two columns compare with the dense calculation in the same
orbitals. All values are in hartree.

| Model | Racah B | Racah C | Max matrix difference | Max V difference |
|---|---:|---:|---:|---:|
| QD-SC-NEVPT2 | 0.00276136 | 0.01403699 | 2.25e−12 | 1.11e−12 |
| DCD-CAS(2) | 0.00284123 | 0.01423999 | 7.88e−11 | 3.86e−11 |

Use `python -m benchmarks.ailft_integrals` for these comparisons.
The example is a control in a minimal basis. Selecting the triplet
alone leaves some individual parameters undetermined. Use both spin
sectors when comparing all parameters.

## Complete spaces with more than one shell

`multistate(mf, field, model='dcd-cas2')` accepts the output of
`ailft_shells.two_shell` or `ailft_three.three_shell` computed with the same
reference, orbitals and integral options. Use `model='qd-nevpt2'` for the
coupled and diagonal fits. Both calls use the existing dressing equations.
The tests here concern the integrals and fit only. They do not resolve
the dependence on the choice of degenerate QD roots.

For each included spin, subtract the bare matrix in the spin basis from
the dressed one. Lift this correction into the $M=S$ determinant space,
using the permutation from PySCF string addresses to the shell order.
Add its projections to the right hand side and to the target norm of
the least squares fit. This leaves the ranks and linear dependencies of
the field operators unchanged. The energies on `q.fit` are eigenvalues
of the target without the core, even for a nonzero fit residual.

- Supply one complete CAS block and all roots of each chosen spin. The
  default `dense_limit=2000` counts determinants per spin projection.
  Restricted occupations and disconnected subspaces are rejected.
- By default only the intra-shell monopoles are fixed at the orbital
  integrals. To keep the original constraints use `fixed=field.casci.fixed`.
  A sequence fixes named parameters at their integral values and a
  dictionary specifies the values. Check the rank before using parameters.

`python -m benchmarks.ailft_multishell` builds each column independently
with PySCF's determinant Hamiltonian and solves the dense linear system
by least squares. For two electrons on asymmetric s+p, s+d and s+p+d
models with external orbitals, all 13, 26 and 59 free parameters agree to
$1.92\\times10^{-13}$ Eh for both models. The recovered target spectra
agree to $1.67\\times10^{-13}$ Eh. The largest off-diagonal coupling
is 0.155 Eh. Tests also cover the zero-external DCD limit, changes of
root order and sign, deficient rank and a fitted FIC calculation on A100.

For a core-containing example run `vf3()` from the same benchmark.
The default weight criterion did not select a 4s-like canonical
virtual in distorted VF₃/STO-3G. We project the V 4s AO onto the
complement of the core and 3d shell (norm 0.5494), normalize it and
supply its column explicitly. The 21 singlet and 15 triplet roots give
the following fits in hartree. The last column compares the parameters
to the dense solve. The matrix RMS measures the error of the field model.

| Model | F0sd | F2dd | F4dd | Matrix RMS | Max parameter difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| DCD-CAS(2) | 0.445694 | 0.236462 | 0.170643 | 0.003531 | 2.89e-15 |
| QD-SC-NEVPT2 | 0.509207 | 0.235086 | 0.174701 | 0.003553 | 3.56e-15 |

## Definition

**QD-NEVPT2.** For the CASCI roots $I,J$ of one spin

$$ H_{IJ} = E_I\delta_{IJ} + \tfrac12 (B_{IJ}+B_{JI}), \qquad
 B_{IJ} = \sum_{\mu} \frac{\langle I|H|\mu_J\rangle\langle\mu_J|H|J\rangle}{E_J-E_{\mu_J}} . $$

The perturbers $\mu_J$ and their energies belong to root $J$, in the canonical
orbitals of root $J$. $E+B$ is the second-order Bloch Hamiltonian
of Angeli et al. and is not symmetric. We use its **symmetrized** form, the
existing [QDNEVPT2](../electrolites/mrpt2_multistate.py). For perturbers common to
all roots this is exactly second-order canonical Van Vleck theory, with the
mean of the two denominators. It is not a des Cloizeaux transformation of
the Bloch matrix, which would orthonormalize its eigenvectors. For isolated
zeroth-order levels the energy shifts agree through second order. At
degeneracy the symmetrization can change the leading splitting. See the
[Bloch equation audit and paired tests](M5_QD_NEVPT_BLOCH.md).
The ORCA 7 manual (section 3.18.12) describes its
`QD_VanVleck` Hamiltonian as the same symmetrization.

**DCD-CAS(2).** $H_{IJ}$ is the dressed matrix of [M5_DCDCAS.md](M5_DCDCAS.md). With bias
correction it is $C E C^T$, with the dressed states $C$ and all corrected
energies $E$. The Fock matrix uses the average density $(n/m)\,1$ of the shell.

**Transformation.** Let $c_I$ be the CASCI roots over the orthonormal spin
functions of the shell with $M=S$. The fit uses

$$ \mathbf H^S = \mathbf C\,\mathbf H^{\rm eff}\,\mathbf C^T - E_{core}\mathbf 1 , \qquad
 \mathbf C=(c_1,c_2,\dots) . $$

The ligand-field matrices are known in the same basis, so states are never
assigned to ligand-field states. A new phase or order of the
roots changes $\mathbf C$ and $\mathbf H^{\rm eff}$ together and cancels. The fit
itself is that of [M4_AILFT.md](M4_AILFT.md).

**Complete roots.** $\mathbf C$ must be square. With missing roots the
Hamiltonian is not defined in the whole space, and any extension would be a
choice. The code raises an error that states both numbers. It also rejects
vectors that are not orthonormal, not of the given spin, or not eigenvectors.

## What is invariant

| Change | QD-NEVPT2 | DCD-CAS(2) |
|---|---|---|
| Phases and order of roots | invariant | invariant |
| Rotation of the active orbitals | invariant (8 decimals in the test) | invariant |
| Rotation inside degenerate CASCI levels | **not invariant** | invariant |

The couplings do **not** remove the known defect of diagonal
NEVPT2. The contracted perturbers are built from each root, so a rotated
set of degenerate roots spans other perturbers. Largest changes under three random
rotations of all degenerate roots (cm⁻¹, def2-SVP):

| Case | Model | $B$ | $C$ | Levels of $V$ | Splitting of degenerate levels, over the runs |
|---|---|---:|---:|---:|---|
| Ni²⁺ | SC, diagonal / QD | 0.45 / 0.45 | 0.37 / 0.37 | 1.1 / 3.2 | 48 to 57 |
| | FIC, diagonal / QD | 0.28 / 0.28 | 0.18 / 0.18 | 1.4 / 2.0 | 43 to 50 |
| | DCD-CAS(2) | 0.00 | 0.00 | 0.00 | 0.0 |
| CrF₄ | SC, diagonal / QD | 2.1 / 1.7 | 7.0 / 4.2 | 4.8 / 12.9 | 40 to 90 |
| | FIC, diagonal / QD | 2.2 / 1.6 | 4.1 / 4.0 | 7.9 / 16.7 | 44 to 84 |
| | DCD-CAS(2) | 0.00 | 0.00 | 0.00 | 0.007 |

The splitting is that of the QD matrix. Three rotations give only the order
of magnitude: in another set of three for CrF₄, $B$ varied by 5 and $C$ by 16 cm⁻¹.

For Ni²⁺ one Fock operator for all roots in place of the state-specific ones
reduced the splitting from 52 to 38 (SC) and from 49 to 21 cm⁻¹ (FIC) in one run each. The
contraction alone therefore breaks the symmetry. The common Fock
operator is not offered here.

The exact size depends on the roots that the diagonalization returns. `splitting`
reports it for each run: the largest splitting of a degenerate CASCI level
in the effective Hamiltonian. Use DCD-CAS(2) for atoms and for complexes of high
symmetry, or do not interpret parameters beyond this spread.

## Results

cm⁻¹, all electrons correlated, def2-SVP, geometries in
[benchmarks/ailft_multistate.py](../benchmarks/ailft_multistate.py).
Levels are the eigenvalues of $V$.

| Case | Method | $B$ | $C$ | Levels of $V$ | Energy RMS |
|---|---|---:|---:|---|---:|
| VF₃ d², distorted | CASSCF | 917.3 | 3556.4 | 0, 1828, 2434, 17892, 18026 | 430 |
| | SC-NEVPT2, diagonal | 887.2 | 3071.0 | 0, 2540, 3128, 19002, 19118 | 734 |
| | QD-SC-NEVPT2 | 777.6 | 3150.3 | 0, 2858, 3529, 19840, 19992 | 733 |
| | DCD-CAS(2), order 0 | 835.6 | 3242.4 | 0, 3316, 4047, 21625, 21775 | 399 |
| | DCD-CAS(2), order 1 | 783.3 | 3188.0 | 0, 3190, 3867, 20379, 20518 | 517 |
| CrF₄ d², tetrahedral | CASSCF | 941.8 | 3599.2 | 0 (2×), 11320 (3×) | 725 |
| | SC-NEVPT2, diagonal | 900 | 2820 | 0, 9, 11940 to 11945 | 1929 |
| | QD-SC-NEVPT2 | 734 | 3127 | 0, 4, 12905 to 12947 | 1578 |
| | DCD-CAS(2), order 1 | 755.2 | 3155.4 | 0 (2×), 12520 (3×) | 1422 |
| Ni²⁺ d⁸ | SC-NEVPT2, diagonal | 1224 | 4439 | within 3 | 486 |
| | QD-SC-NEVPT2 | 1224 | 4439 | within 7 | 486 |
| | DCD-CAS(2), order 1 | 1220.9 | 4446.4 | 0 (5×) | 480 |

The couplings lower $B$ by 110 to 170 cm⁻¹ in the two halides. They do not
always reduce the fit error. In the free ion they do not change $B$ and $C$.

## Validation

`python -m pytest tests/test_ailft_multistate.py`:

- **Synthetic ligand fields** (d², d⁷, f²) are recovered to 1e-9 Eh from roots of another
  Hamiltonian in random order and with random signs.
- **No correction.** A d shell without core and virtual orbitals has no perturbers. Both models return
  the CASCI fit to 1e-10 Eh.
- **No couplings.** With the off-diagonal part removed, $V$, $F^2$ and $F^4$ equal
  those of `ailft(pt2='sc-nevpt2')`, which uses PySCF's NEVPT2 code, to 1e-8 Eh (3e-14 Eh in $V$ in one run with 10 threads).
- **Energies.** The fitted matrix has the eigenvalues of the multistate method to 1e-10 Eh.
- **Rotations.** A random rotation of the five active orbitals, with reordered
  roots and changed signs, gives the same operator to 1e-8 Eh.
- **Degenerate roots** in Ti²⁺: DCD-CAS(2) is invariant to 1e-9 Eh, QD-NEVPT2 is not.
- **CPU and GPU** matrices of QD-NEVPT2 (SC and FIC, triplets of VF₃) agree to 1e-9 Eh.

### ORCA 7.0.0

The orbitals are optimized independently. As for the
[diagonal fit](M4_AILFT.md#orca-700), ORCA counts each off-diagonal element once in a
basis of configuration state functions, and its active orbitals differ by a
small rotation. `replay` takes both from ORCA and keeps our effective Hamiltonian.
We do not use this counting, because its result depends on the basis.
Largest differences of `replay` from ORCA, in hartree, $V$ without its trace:

| Case | Method | $V$ | $F^2$ | $F^4$ |
|---|---|---:|---:|---:|
| VF₃ | SC-NEVPT2, diagonal | 1.8e-6 | 1.6e-6 | 3.6e-6 |
| | QD-SC-NEVPT2 | 1.8e-6 | 3.1e-7 | 6.9e-8 |
| | DCD-CAS(2), order 0 / 1 | 2.7e-6 / 2.0e-6 | 5.4e-8 / 4.3e-8 | 2.0e-8 / 5.0e-9 |
| CrF₄ | DCD-CAS(2), order 0 / 1 | 2.4e-7 / 3.0e-7 | 5.0e-9 / 2.2e-9 | 4.3e-8 / 4.5e-8 |
| | QD-SC-NEVPT2 | 1.5e-4 | 1.4e-4 | 2.9e-4 |
| Ni²⁺ | DCD-CAS(2), order 0 / 1 | 6.0e-10 / 5.7e-10 | 9.8e-10 / 1.3e-9 | 3.9e-10 / 2.5e-10 |
| | QD-SC-NEVPT2 | 2.3e-5 | 6.3e-6 | 6.0e-5 |

- **Without replay** the same VF₃ QD-NEVPT2 Hamiltonian gives $B$, $C$ = 777.6, 3150.3 against
  770.3, 3223.0 cm⁻¹ in ORCA. The levels of $V$ agree to 0.2 cm⁻¹.
- **VF₃ energies.** The QD-NEVPT2 energies differ by up to 4.7e-6 Eh. ORCA omits perturbers of small
  norm. The diagonal corrections differ by up to 4.6e-6 Eh without this cutoff and by 1.2e-7 Eh with
  PySCF's cutoff of 1e-6. With screened diagonal elements the energies agree to 6e-7 Eh, the digits that ORCA prints.
- **CrF₄ and Ni²⁺.** The contracted methods differ much more where roots are degenerate (energies by 2.7e-4 and
  5.7e-5 Eh), while DCD-CAS(2) agrees in the same orbitals. This matches the missing invariance above
  in kind and size. We did not import the CI vectors of ORCA, so it is not proved.
- The offset of $V$ is that of the reference energy. ORCA pairs levels by overlap in its RMS value and we pair
  them by energy. The remaining differences of that number in `replay` (VF₃: 674.8 against 675.5 cm⁻¹ for QD-NEVPT2, 357.6 against
  363.8 for DCD-CAS(2) order 0) are probably due to this. It was not checked here.
- The ORCA manual states that AILFT with QD-NEVPT2 needs the complete set of roots and is skipped
  otherwise. It allows incomplete roots for DCD-CAS(2). This module always needs all roots of each included spin.

## Limits

- One d or f shell or a complete two- or three-shell space with a closed-shell core. Exact and
  density-fitted integrals support nonrelativistic and spin-free one-electron
  X2C Hamiltonians. No spinor or two-electron picture change is included.
  ECP references were not tested.
- f shells were run once, for free Pr³⁺ (f², PySCF set `sarcdkh`, 49 roots) without a reference value: $F^2,F^4,F^6$ =
  0.37139, 0.25893, 0.17131 Eh with QD-SC-NEVPT2 (9 minutes on one A100) and 0.37162, 0.25973, 0.17200 Eh with
  DCD-CAS(2) (34 s on the host), against 0.44201, 0.27755, 0.19970 Eh for CASSCF. The energy RMS is 1032 and 1020 cm⁻¹.
  QD-NEVPT2 splits degenerate levels by 56 cm⁻¹.
- QD-NEVPT2 treats all pairs of roots, 25 roots for d² with two spins. VF₃ took about one minute on 8 threads, CrF₄ 90 to
  100 s. d⁴ to d⁶ have up to 75 roots per spin and were not run.
- QD-NEVPT2 with strong contraction also depends on the orientation of degenerate core and virtual orbitals
  ([MRPT2_PLAN.md](MRPT2_PLAN.md)).
- The bias correction of DCD-CAS(2) is an expansion and becomes large for high roots.
- In the one-shell fit $F^0$ is that of the CASCI. The trace of $V$ contains the correlation energy.
- The spin-orbit constant is that of `ailft`.

## Sources

- C. Angeli, S. Borini, M. Cestari, R. Cimiraglia, *J. Chem. Phys.* **121**, 4043 (2004),
  [DOI 10.1063/1.1778711](https://doi.org/10.1063/1.1778711), QD-NEVPT2.
  Equations (5)–(6) and (15)–(19) checked in the [Bloch audit](M5_QD_NEVPT_BLOCH.md).
- L. Lang, K. Sivalingam, F. Neese, *J. Chem. Phys.* **152**, 014109 (2020),
  [DOI 10.1063/1.5133746](https://doi.org/10.1063/1.5133746), the Hermitian variant. Cited from the ORCA manual, not read.
- S. Pathak, L. Lang, F. Neese, *J. Chem. Phys.* **147**, 234109 (2017), DCD-CAS(2).
- M. Atanasov, D. Ganyushin, K. Sivalingam, F. Neese, *Structure and Bonding* (2012),
  [DOI 10.1007/430_2011_57](https://doi.org/10.1007/430_2011_57), AILFT.
- ORCA 7.0 manual, sections 3.15.16 (AILFT with both Hamiltonians) and 3.18.12 (`QDType`).

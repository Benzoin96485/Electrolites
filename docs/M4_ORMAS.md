# M4 RAS and ORMAS configuration interaction and CASSCF (H01)

`electrolites.ormas` solves the CI problem in an incomplete active space and
optimizes the orbitals for it. The active orbitals are split into subspaces
and each determinant $D$ satisfies

$$ n_S^{\min} \le \sum_{p \in S} (n_{p\alpha} + n_{p\beta}) \le n_S^{\max}
   \quad \text{for every subspace } S $$

(occupation restricted multiple active spaces, ORMAS). RAS is the case of
three subspaces: at most $h$ holes in RAS1, any occupation of RAS2 and at
most $p$ electrons in RAS3. These are the definitions of Ivanic for ORMAS and
of Olsen and co-workers for RAS, who state the RAS1 limit as a minimum number
of electrons.

## Use

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import ormas

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz')
mf = scf.RHF(mol).run()

# (orbitals, min, max electrons) in the order of the active orbitals
spaces = [(4, 6, 8), (4, 0, 2)]
spaces = ormas.ras(8, 4, 2, 0, 4, 2)      # the same: nelec, n1, holes, n2, n3, particles

mc = ormas.restrict(mcscf.CASSCF(mf, 8, 8), spaces)
fci.addons.fix_spin_(mc.fcisolver, ss=0)  # optional spin penalty
mc = mc.newton()                          # see "Orbital optimization"
mc.kernel()
```

`restrict` takes a CASCI or CASSCF object of PySCF or of `casscf_gpu` and
returns a new one. The CI solver alone is `ormas.ORMASSolver(spaces)`, a
PySCF `fcisolver` with `kernel` (several roots), `contract_2e`,
`contract_ss`, `make_hdiag`, `pspace`, `spin_square`, spin-resolved and
spin-traced one- and two-particle density and transition density matrices,
`large_ci`, state averaging and `fix_spin_`. CI vectors are one-dimensional;
`to_fci` expands them to PySCF's full-CI matrix. Set `fcisolver.nroots` for
more roots. The multiplicity is controlled by $M_S$ (the electron numbers)
and by the penalty; there is no spin-adapted (CSF) basis.

## Method

Strings of one spin are grouped by their occupations of the subspaces. The
CI vector is a set of dense blocks, one per allowed pair of an alpha and a
beta group. For the opposite-spin part

$$ D^{K_\alpha K_\beta}_{qs} = \langle K_\alpha K_\beta |
   a_{q\alpha} a_{s\beta} | C \rangle , \quad
   E^{K_\alpha K_\beta}_{pr} = \sum_{qs} (pq|rs) D^{K_\alpha K_\beta}_{qs} ,
   \quad
   \sigma_I \mathrel{+}= \sum \langle K_\alpha K_\beta | a_{p\alpha}
   a_{r\beta} | I \rangle E^{K_\alpha K_\beta}_{pr} $$

with $K$ the strings with one electron removed and only those orbital pairs
that lead back into the space. The same-spin part uses strings with two
electrons removed and $(pq|rs) - (ps|rq)$, the one-electron part strings
with one electron removed. All matrix elements between two included
determinants are exact. A product $E_{pq} E_{rs}$ is therefore normal
ordered first; its intermediate states can lie outside the space. The
published algorithms reach the same matrix elements in other ways: Olsen and
co-workers order the excitations so that no intermediate string leaves a RAS
space, and Ivanic generates single and double replacements directly.

$\hat S^2$ does not change the occupation of any orbital. The space is closed
under it, and exact eigenvectors have a pure spin. The first guess
diagonalizes $H$ over the lowest (400) determinants, completed to whole spin
families. Without a penalty the solver converges a few roots more than asked
for, so that a root of one spin does not hide a lower one of another.

The work is done with sparse gather and scatter matrices and BLAS on
`lib.num_threads()` threads. There is no GPU version of the CI step. The
one-step GPU CASSCF uses it with integrals from the GPU (water, cc-pVDZ,
RAS(8: 4 2 / 0 / 4 2) without the added rotations: 1e-13 Eh from the CPU).
`.newton()` returns PySCF's optimizer, which runs on the CPU, also for a GPU
CASSCF.

## Orbital optimization

In a complete active space rotations among active orbitals are redundant. In
ORMAS a rotation between two subspaces $S$ and $T$ changes the energy unless
their union is complete, that is unless for every included occupation all
others with the same $n_S + n_T$ are included as well.
`ormas.rotation_pairs` applies this test, and `restrict` adds exactly those
rotations to PySCF's variables (a restricted form of `internal_rotation`).
Rotations inside a subspace remain redundant. This agrees with the articles:
Malmqvist and co-workers optimize the rotations between the three RAS spaces
and leave out those within a space, and Ivanic requires active-active
rotations for ORMAS-SCF. The test for pairs that are redundant in special cases is ours.

These rotations couple strongly to the CI vector, as Malmqvist and co-workers
also note. PySCF's one-step optimizer
treats that coupling approximately and often did not converge in 60 macro
iterations here, while the second-order optimizer (`.newton()`) took 5 to 17.
Use `.newton()`. It stagnates at a total gradient of about 1e-6 to 2e-5, so
that `conv_tol_grad` below 1e-5 is not reliable.

`active_rotation=False` omits these rotations. The energy then depends on
the starting orbitals and on the path of the optimization.

Incomplete spaces have many local minima, because the optimizer can exchange
orbitals between subspaces. Inspect the active orbitals and compare several
starting points. Natural active orbitals (`natorb`, `cas_natorb`) are not
available, since a rotation that mixes subspaces does not preserve the
wavefunction; it raises an error.

## Validation

`tests/test_ormas.py`, PySCF 2.13 as the independent reference:

| Check | Largest difference |
|---|---|
| $H$, $S^2$ and diagonal, 7 spaces (CISDT, CISDTQ, ORMAS, open shell), against the projected full-CI matrix | 3e-14 |
| densities and transition densities against full CI | 2e-15 |
| roots against dense diagonalization | below 1e-9 Eh |
| water 6-31G, RAS singles and doubles against CISD | 1.4e-10 Eh |
| one unrestricted partition against CASSCF(6,6) | below 1e-8 Eh |
| 1- and 2-particle densities as derivatives of the energy, two step sizes | below 1e-6 |
| energy under rotations inside the subspaces | below 1e-9 Eh |
| $dE/d\kappa$ between subspaces, CI solved again, two step sizes, water CASSCF(4,4) with up to double excitations | 1e-6 (above 1e-5 if the rotations are omitted) |
| water cc-pVQZ, ORMAS-SCF with 6 orbitals, against the published energy | 4e-7 Eh |

**Published values.** Ivanic gives total energies of water in cc-pVQZ at
geometries rounded to 0.001 Å and 0.1°. The two ORMAS cases have four groups with
two electrons each.

| Case | Determinants, article / here | Article / Eh | Here / Eh |
|---|---|---|---|
| CASSCF, 8 electrons in 6 orbitals | - | -76.118535 | -76.1185345 |
| ORMAS-SCF, 6 orbitals | 18 / 18 | -76.116511 | -76.1165106 |
| ORMAS-SCF, 8 orbitals | 454 / 454 | -76.187994 | -76.1879933 |

The second row is a test; the others are one-off runs. The determinant
numbers of all 38 RAS spaces in Table II of Olsen and co-workers (Ne, 8 electrons in 18
orbitals, up to 1 172 112 determinants of $A_g$ symmetry) are also reproduced
(one-off count).

### ORCA 7.0.0

`benchmarks/ormas.py` replays stored ORCA energies and orbitals without ORCA
(cc-pVDZ, all with one root). ORCA omits the active-active rotations, unlike
the RASSCF and ORMAS-SCF articles; its
manual warns that the energy depends on the choice of active orbitals. The
CI energies are therefore compared at ORCA's final orbitals.

| Case | ORCA / Eh | this module - ORCA / Eh | largest active-active gradient | lowering by the added rotations / mEh |
|---|---|---|---|---|
| H2O RAS(8: 4 2 / 0 / 4 2) | -76.097690230 | -3e-11 | 1.5e-2 | 44.57 |
| N2 1.2 Å RAS(10: 2 1 / 4 / 2 1) | -109.019060275 | -1.1e-10 | 2.0e-3 | 0.45 |
| N2 1.4 Å ORMAS(6: 2 1 3 / 2 1 3 / 2 1 3), CSFCI | -108.716774849 | 2e-11 | 3.2e-2 | 8.52 or more |
| O2 triplet RAS(8: 3 1 / 2 / 1 1) | -149.609461121 | 4e-10 | below 1e-10 (symmetry) | 0.00 |

The energies agree. ORCA's own orbital gradient (without the active-active
part) is below 1e-6, the active-active gradient is not. Including it lowers
the energy by the amounts in the last column. These are local minima reached
from ORCA's orbitals, sometimes with a different set of active orbitals. The
ORMAS case reached two different ones (-108.7253 and -108.9794 Eh) in runs
that differed only in the numerical noise of the CI vectors.

One ORCA option differs. With `CIStep ACCCI` the energy of the ORMAS case is
56.7 mEh below that of `CIStep CSFCI` *in ORCA itself* at the same orbitals.
This module agrees with the CSFCI value (4e-10 Eh). The cause inside ORCA is not known. ORCA's `CFGCI` accepts
RAS but not ORMAS input. ORCA has no reference for the energies with the
added rotations; they rest on the finite-difference check above.

### Cost

CPU node, 16 threads, shared with other jobs:

| Space | Determinants | one $\sigma$ | densities | CI energy to 1e-10 Eh (with penalty) |
|---|---|---|---|---|
| CAS(12,12) | 853 776 | 0.5 s | 0.3 s | - |
| N2 cc-pVTZ RAS(10: 2 1 / 6 / 12 2) | 362 800 | - | 0.1 s | 5 s |
| N2 cc-pVTZ RAS(10: 2 2 / 6 / 16 2) | 1 529 460 | - | 0.4 s | 15 s |
| RAS(14: 4 2 / 6 / 14 2) | 4 021 332 | 3.7 s | 2.4 s | - |

PySCF's full-CI $\sigma$ for CAS(12,12) takes 0.07 s, so this solver is for
incomplete spaces only. One second-order CASSCF iteration for the 362 800
determinants took about 12 s.

## Limits

- At most 62 active orbitals, real orbitals, no point-group symmetry.
- No three- and four-particle densities, therefore no NEVPT2 or CASPT2 on an
  ORMAS reference. The perturbers of these methods also assume a complete
  active space.
- No nuclear gradients: PySCF's CASSCF gradient expressions assume that all
  orbital and CI parameters are stationary. This holds with the added
  rotations (Ivanic uses the CASSCF gradient for this reason) but was not tested.
- State averaging was tested for two roots of one spin.

## Sources

- J. Ivanic, J. Chem. Phys. 119, 9364 (2003), doi:10.1063/1.1615954 (ORMAS)
- J. Olsen, B. O. Roos, P. Jorgensen, H. J. Aa. Jensen, J. Chem. Phys. 89,
  2185 (1988), doi:10.1063/1.455063 (RAS determinant CI)
- P. A. Malmqvist, A. Rendell, B. O. Roos, J. Phys. Chem. 94, 5477 (1990),
  doi:10.1021/j100377a011 (RASSCF)

The definitions, the rotations and the published numbers above were checked
against these articles. The working equations of the $\sigma$ vector and the
densities were derived here and tested numerically.

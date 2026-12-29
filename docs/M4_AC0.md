# AC0 and NEVPTS on CASSCF and CASCI references

[H05](Electrolites_Next_Development_Plan.md) adds two correlation energies
for a complete-active-space reference that need fewer density matrices
than NEVPT2. AC0 is the linearized adiabatic connection based on the
extended random phase approximation (ERPA) and uses one- and two-particle
reduced density matrices (RDMs). NEVPTS (NEVPT within singles) uses RDMs up
to rank three. AC0D corrects AC0 for excited roots. All are in
[ac0](../electrolites/ac0.py). The full adiabatic
connection is included as a dense reference for small systems.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites import ac0

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 4, 4).run(conv_tol=1e-10)

r = ac0.analyze(mc, nfrozen=1)                # AC0
n = ac0.analyze(mc, 'NEVPTS', nfrozen=1)
print(r['total'], r['components'], r['classes'])

s = ac0.spectrum(sa_mc)                       # all states of a state average
d = ac0.spectrum(sa_mc, 'AC0D')               # better excitation energies
print(d['states'][1]['transitions'])
print(s['excitation'], s['reference_excitation'])

full = ac0.adiabatic_connection(mc)           # small systems only
```

| Argument | Meaning |
|---|---|
| `root` | State of a multi-root or state-averaged reference. Its own RDMs define H0 |
| `nfrozen` | Lowest core orbitals left uncorrelated |
| `density_fit`, `auxbasis` | `None` follows the reference. A fitted run uses the fit in every integral, the Fock matrix included |
| `backend` | `'cpu'`, `'gpu'` or `None` (GPU for a `casscf_gpu` reference) |
| `active_algorithm` | `'auto'`, `'dense'` or `'direct'`. Above eight active orbitals the default is direct for NEVPTS or GPU calculations |
| `workspace_mb` | Target in MiB for direct determinant tiles and external pair blocks (512 by default). See [memory limits](M4_AC0_LARGE.md) |
| `metric_thresh` | Smallest metric eigenvalue kept, default 1e-8 |
| `occ_thresh`, `null` | Treatment of equal natural occupations in AC0, see below |
| `assign` | AC0D: `'order'` (default) or `'overlap'`, see below |
| `negative` | `'drop'` (default) or `'keep'` active excitations below an excited reference state |

| Result | Meaning |
|---|---|
| `reference`, `correlation`, `total` | Energies in hartree |
| `components` | Nine terms by index blocks, for example `it,uv` |
| `classes` | The same terms under the NEVPT2 class names |
| `active_excitations`, `omitted_excitations` | Zeroth-order excitation energies inside the active space |
| `occupations`, `brillouin` | Natural occupations, and the largest $\lvert\langle HE_{pq}\rangle\rvert$ between orbital spaces |
| `unstable_excitations` | Number of active excitations left out because $\omega^2<10^{-6}$ Eh² |
| `transitions` | AC0D: the term of each lower root |
| `min_abs_denominator` | Smallest absolute energy denominator |
| `active_algorithm`, `active_tile_columns` | Algorithm used, and largest determinant tile when direct |

## Definition

Core, active and virtual orbitals are $i,j$, $t,u,v,w$ and $a,b$. $H_0$ is
Dyall's Hamiltonian of the chosen state. The zeroth-order excitations are
one-body operators $O_m=\sum_{pq}Z^m_{pq}E_{pq}$ in four separate blocks:
core to virtual, core to active, active to virtual and active to active.
With excitation energies $\omega_m$ and transition densities
$T^m_{pq}=\langle 0\vert E_{pq}O_m\vert 0\rangle$, both methods are

$$
E=-\frac12\sum_{mn}
\frac{\left[\sum'_{pqrs}(pq\vert rs)\,T^m_{pq}T^n_{rs}\right]Q_{mn}}
{\omega_m+\omega_n}.
$$

The prime removes integrals with four active indices, whose correlation is
in the reference.

**AC0.** The active block solves the ERPA equations

$$
\langle[X,[H_0,O_m]]\rangle=\omega_m\langle[X,O_m]\rangle,\qquad
\langle[O_m^\dagger,O_m]\rangle=1,\qquad
Q_{mn}=-\langle[O_m,[H,O_n]]\rangle .
$$

$X$ runs over the active $E_{tu}$. This is the first-order term of the
adiabatic connection $H_\alpha=H_0+\alpha(H-H_0)$ with the one-particle
density held fixed, integrated over $\alpha$. In terms of the integrand
$W_\alpha$ it is $\frac12 W'_{\alpha=0}$. $Q$ is the mean of the two orders
of the double commutator. They agree when the orbitals are stationary.

For open shells the excitation operators are $E_{pq}$, equal for both spins,
and only spin-summed density matrices enter. This is the choice of
Pastorczak et al. (2019). Excitations that change the total spin are not
included.

**NEVPTS.** The active block diagonalizes $H_0$ in the functions
$(E_{tu}-\langle E_{tu}\rangle)\vert0\rangle$ with their ordinary overlap,
and $Q_{mn}=\langle HO_mO_n\rangle$ with the active operator acting first.
Two points are not explicit in any article read:

- The reference itself is excluded from the active functions. With it, the
  numerator would contain the bare Coulomb field of the active density. For
  water in Hartree-Fock orbitals that changes the energy by 0.4 Eh. For
  state-specific CASSCF orbitals it makes no difference. The corresponding
  AC0 sum of Guo and Pernal (2024, Eqs. 75 and 78) also runs over
  $m\ne0$ only, with the change of the reference density neglected.
- The order of $O_m$ and $O_n$ matters only if the orbitals are not
  stationary for the state. The order above reproduces ORCA 7.

The components `ia,jb`, `ia,jt` and `ia,tb` are equal to the FIC-NEVPT2
classes V0_ijab, V1_ija and Vm1_iab. AC0 and NEVPTS differ only in
`it,uv`, `ta,uv` and `ia,tu`.

## Singular metrics

Orbitals with occupation exactly 2 or 0 occur in ordinary cases. A triplet
with two electrons in three orbitals has occupations 1, 1, 0. The active
space is kept as it is:

- Core-to-active and active-to-virtual blocks use the eigenvectors of
  $2\delta_{tu}-\gamma_{tu}$ and $\gamma_{tu}$ above `metric_thresh`. The
  operators removed for occupations 2 and 0 annihilate the reference, so
  this is exact.
- Rotations between active orbitals of equal occupation have no ERPA
  metric. They are left out below `occ_thresh=1e-4` (`null='drop'`). For
  occupations 2, 2 or 0, 0 this is exact. For equal fractional occupations
  it is our choice, because it keeps the energy independent of how a
  degenerate pair is oriented. The articles use the inverse square root of
  the metric and give neither a rule nor a threshold for this case.
- Active excitations with $\omega^2<10^{-6}$ Eh² or complex $\omega^2$ are
  left out of AC0, as in Guo and Pernal (2024), and counted in
  `unstable_excitations`. They occur for excited roots of ordinary
  molecules, for example the 1B2 state of furan. The full adiabatic
  connection raises an error instead.
- **AC0 is discontinuous at such points.** An arbitrarily small difference
  of the two occupations brings the pair back with a finite effect. In
  benzene CAS(6,6)/def2-SVP the step is 1.1e-4 Eh, in H₃⁺ CAS(2,3) it is
  8e-6 Eh, and in N₂ CAS(6,6) there is none. `null='limit'` gives the value
  just beside the point, which does depend on the orientation. A geometry
  given with three decimals or an SCF tolerance is enough to split the
  occupations by a few 1e-6. The threshold is therefore not smaller. The
  result `equal_occupations` counts the fractional pairs left out. A
  potential curve that crosses the threshold can show a step of this size.
- AC0 can have no active excitation at all, as in a triplet with two
  electrons in two orbitals. The component `it,ua` remains.

NEVPTS is sensitive to small metric eigenvalues. In water CAS(4,4), with
occupations between 1.999 and 0.001, eigenvalues near 5e-7 change the
energy by 2e-6 to 2e-5 Eh. The default keeps them.

## Excited states

Every root uses its own density, with canonical core and virtual orbitals
for that density. For an excited root the ERPA has excitations with
negative energy that lead to lower roots. Drwal et al. (2021) discard them
as spurious, and ORCA leaves them out. ORCA also leaves them out of NEVPTS.
An excitation below 1e-6 Eh, to a degenerate partner of the reference root, is
left out with them. Its sign is rounding noise.
Guo and Pernal (2025) seem to keep them there, since they report that
omitting them changes little. In water below, keeping them changes NEVPTS
by −0.0054 Eh for root 2. `negative='keep'` includes them with their sign,
and only then is the energy the slope of the adiabatic connection. Energies
in hartree for water, 6-31G, CAS(4,4), averaged over three singlets:

| Root | CASSCF | AC0 | AC0, kept | AC0D | NEVPTS | FIC-NEVPT2 (ORCA) |
|---|---|---|---|---|---|---|
| 0 | −75.971787 | −76.102992 | −76.102992 | −76.102992 | −76.106369 | −76.125188 |
| 1 | −75.697961 | −75.802020 | −75.802020 | −75.801576 | −75.799844 | −75.807843 |
| 2 | −75.623294 | −75.717641 | −75.722849 | −75.723759 | −75.718974 | −75.730079 |

Guo and Pernal report mean absolute errors against CC3 of 0.66 eV for AC0,
0.73 eV for NEVPTS and 0.29 eV for NEVPT2 on organic molecules. Neither
method is a replacement for NEVPT2 excitation energies. Orbitals of a state
average are not stationary for one state. The `brillouin` value shows by how
much, and no correction for it is part of either method.

### AC0D

The ERPA of an excited root $Q$ lacks most transitions down to lower roots.
AC0D takes them from the AC0 calculations of the lower roots $P$, where the
same transition goes up:

$$
E^{\mathrm{AC0D}}_Q=E^{\mathrm{AC0}}_Q+\sum_{P,\,E_P<E_Q}D_{P\to Q}.
$$

$D_{P\to Q}$ is the part of the AC0 energy of $P$ that contains the active
excitation $P\to Q$. It has contributions from `it,uv`, `ta,uv` and
`ia,tu`. All lower roots of the same spin must be in the reference, and all
roots must share their orbitals. Four points need care:

- **Factor of two.** In the energy expression above the excitation occurs
  as $m$ and as $n$. Eq. 88 of Guo and Pernal (2024) contains both terms.
  Eq. 68 of Drwal et al. (2021), read literally, contains one of them and is
  half as large. The published numbers of both articles agree with the full
  term, which is used here. For 2 ¹A₁ of furan the correction is
  −0.20 eV in our calculation and in both articles. Half of it would be
  −0.10 eV.
- **Assignment.** Both articles pair excitations and roots of one symmetry.
  Neither gives a complete rule. `assign='order'` pairs them by increasing
  energy within each symmetry block. The blocks are found from the
  ERPA matrix, so no symmetry input is needed. In a molecule without
  symmetry all roots share one block. `assign='overlap'` takes the excitation
  with the largest share in the CI transition density. The two can differ
  much, 0.40 eV for 1 ¹B₂ of furan, and only the first reproduces the
  published value. The `weight` of each term is that share. It is 1 when the
  ERPA excitation is the CI transition. A small value marks an unreliable
  assignment, which is common when $P$ is itself excited.
- A root without any one-electron transition from $P$, such as a pure double
  excitation, gets no term from $P$. A degenerate set of excitations enters
  with its average.
- The denominators contain $+\omega_{PQ}$, as in both articles. A true
  downward transition would have $-\omega_{PQ}$, as `negative='keep'` has.
  AC0D is therefore an approximation, and its terms can be positive.

Furan, CAS(6,5), average of eight singlets, def2-TZVP, frozen core, in eV:

| State | CASSCF | AC0 | AC0D | AC0D, `overlap` | Published CASSCF, AC0, AC0D |
|---|---|---|---|---|---|
| 2 ¹A₁ | 6.70 | 7.27 | 7.07 | 7.07 | 6.67, 7.26, 7.06 |
| 1 ¹B₂ | 7.78 | 7.43 | 6.52 | 6.92 | 7.81, 7.45, 6.53 |
| 3 ¹A₁ | 10.01 | 10.90 | 9.50 | 9.74 | 9.96, 10.85, 9.34 |

The published values (Drwal et al., Table I) use the TZVP basis. We used an
experimental geometry and chose the number of averaged roots ourselves. The
table is therefore a check of the definition, not of the last digits. The
difference of 0.16 eV for 3 ¹A₁ was not resolved. Recompute it with
`python -m benchmarks.ac0 --furan`. ORCA 7 has no AC0D.

## Validation

[tests/test_ac0.py](../tests/test_ac0.py) has 30 tests. Largest deviations:

| Check | Agreement (Eh) |
|---|---|
| Both methods against vectors in the space of all determinants, BH, singlet, triplet, CASCI and excited root | below 1e-11 |
| AC0 against half the numerical slope of the full connection at two step sizes, also with a frozen core and a 1, 1, 0 triplet | 1e-9 and 1e-8 |
| AC0 with `negative='keep'` against the slope for an excited root | 1e-8 |
| One determinant against RMP2, with and without frozen core | 1e-9 |
| AC0D of four roots and each of its terms against determinant vectors, BH, singlets and triplets | 1e-11 |
| AC0D transition of a two-electron ground state against the CI energy difference | 1e-7 |
| AC0D assignment in water against irreducible representations | 1e-8 |
| AC0D with a helium atom 200 Å away | 1e-7 |
| Random rotations inside core, active and virtual spaces | 1e-10 |
| M_S = 1 and M_S = 0 of one triplet | 1e-8 |
| Two H₂ molecules 1000 Å apart, unequal and equal | 1e-7 |
| GPU against CPU, exact and fitted integrals | 1e-9 |
| H₃⁺ with its symmetry lifted by 1e-6 Å | 1e-8 |

For one closed-shell determinant all nine components together are the RMP2
energy, whichever orbitals are called active.

### ORCA 7.0.0

`python -m benchmarks.ac0` recomputes the table from
[stored orbitals](../benchmarks/data/ac0_orca7.json) without ORCA. It uses
`metric_thresh=5e-7`, because the ORCA NEVPTS energies are consistent with a
cutoff between 4.8e-7 and 6.4e-7, and `occ_thresh=1e-6`.

| Case | Largest class difference, AC0 | NEVPTS |
|---|---|---|
| Water CAS(4,4), all electrons | 2.5e-10 | 1.9e-9 |
| Water CAS(4,4), frozen core | 2.4e-10 | 2.0e-9 |
| Water CASCI in RHF orbitals | 1.2e-9 | 2.3e-9 |
| Water, triplet CAS(4,4) | 1.8e-9 | 1.9e-8 |
| Water, average of singlet and triplet | 1.3e-8 | 2.1e-8 |
| Water, average of three singlets, roots 0 and 1 | 2.0e-9 | 2.4e-9 |
| Water, average of three singlets, root 2 | **2.8e-4** | 1.7e-9 |
| CH₂ triplet, two electrons in three orbitals | 4.2e-9 | 4.9e-9 |
| CH₂, average of two triplets, both roots | 1.7e-10 | 2.2e-10 |
| N₂ CAS(6,6), def2-SVP | 1.3e-9 | 2.2e-9 |
| Water, triplet with two electrons in two orbitals | **6.9e-3** | ORCA stops |
| Water CASCI in RHF orbitals, RI | 3.8e-6 | 3.9e-6 |
| N₂ CAS(6,6), RI | **2.4e-3** | 3.0e-6 |

The differences in bold are explained as follows.

- **Triplet, two electrons in two orbitals.** ORCA prints zero for V0_ia.
  This space has no active ERPA excitation, but the component `it,ua` does
  not need one. Its value of −0.00690 Eh is confirmed by the slope of the
  full connection. ORCA's own FIC-NEVPT2 gives −0.00846 Eh for this class.
  ORCA's NEVPTS stops with a matrix error for the same input.
- **Third singlet root.** An active excitation lies 0.072 Eh below this
  root, and the ERPA matrices are indefinite. Solving the equations through
  the square root of $A_+$ with its negative eigenvalues cut reproduces
  every ORCA class to 3e-8 Eh. The vectors obtained in this way do not solve
  the ERPA equations. That ORCA works like this is inferred from the
  numbers.
- **N₂ with RI.** ORCA's AC0 is not stable for degenerate natural
  occupations. Only tightening its CASSCF convergence changes V1_i from
  −0.00198 to −0.00397 Eh. V0_ia and Vm1_a change as well. Our V1_i is
  −0.00198 Eh for both sets of orbitals, and ORCA without RI gives the same.
  The five classes without active excitations are unaffected. The likely cause is the zero metric of the degenerate pairs.
  This was not confirmed.
- **Other RI differences** (up to 4e-6 Eh) come from the Fock matrix. ORCA
  uses exact integrals there. With an exact Fock matrix the core-virtual
  classes of water agree to 3e-8 Eh and the largest remaining difference is
  1.5e-6 Eh. The integrals used by ORCA for the active Hamiltonian were not
  identified.

## Range and cost

Supported are PySCF CASCI and CASSCF objects and `casscf_gpu` references,
any spin, a full CI vector in the active space, and real orbitals. Selected
CI and DMRG solvers, unrestricted orbitals, periodic systems and complex
wave functions are refused. There are no gradients, properties, level
shifts or couplings between states.

With exact integrals $(ip\vert jq)$ over all occupied and all orbitals is
held in host memory. Density fitting replaces this array by factors.
The GPU accelerates the direct determinant contractions, orbital-pair
contractions and Hermitian active eigensolvers. Both methods diagonalize
matrices over orbital pairs. Dense NEVPTS also constructs a six-index
product of three excitation operators. [Direct NEVPTS](M4_AC0_LARGE.md)
computes the required contractions without storing that product. It has
been tested at CAS(16,16) and CAS(2,50), among other cases.

Benzene CAS(6,6)/def2-TZVP (222 functions, fitted, 6 frozen core orbitals)
takes about 1 s for either method on a shared CPU node, and 0.05 s on one
A100 when the fitted integrals of the GPU CASSCF are reused. GPU and CPU
energies agree to 1e-8 Eh in this case.

Further validation is needed for AC0D in large asymmetric molecules,
heavy elements with a scalar relativistic Hamiltonian, and potential
energy curves.

## Sources

- K. Pernal, Phys. Rev. Lett. 120, 013001 (2018),
  [10.1103/PhysRevLett.120.013001](https://doi.org/10.1103/PhysRevLett.120.013001).
- E. Pastorczak, K. Pernal, J. Chem. Theory Comput. 14, 3493 (2018),
  [10.1021/acs.jctc.8b00213](https://doi.org/10.1021/acs.jctc.8b00213).
  Eq. 46 is the AC0 energy.
- E. Pastorczak, M. Hapka, L. Veis, K. Pernal, J. Phys. Chem. Lett. 10,
  4668 (2019),
  [10.1021/acs.jpclett.9b01582](https://doi.org/10.1021/acs.jpclett.9b01582).
  Open shells.
- Y. Guo, K. Pernal, Faraday Discuss. 254, 332 (2024),
  [10.1039/D4FD00054D](https://doi.org/10.1039/D4FD00054D). Spin-free
  equations by NEVPT2 class, and AC0D in Eqs. 88 and 89.
- D. Drwal et al., J. Phys. Chem. Lett. 13, 4570 (2022),
  [10.1021/acs.jpclett.2c00993](https://doi.org/10.1021/acs.jpclett.2c00993),
  [arXiv:2204.02340](https://arxiv.org/abs/2204.02340). Eqs. 4-20 and the
  supporting information give the group Hamiltonian, the ERPA matrices and
  the AC and AC0 energies used here.
- Y. Guo, K. Pernal, J. Chem. Theory Comput. 21, 5545 (2025),
  [10.1021/acs.jctc.5c00582](https://doi.org/10.1021/acs.jctc.5c00582),
  open access. Eqs. 1-23 define both methods and the nine components.
- D. Drwal, E. Pastorczak, K. Pernal, J. Chem. Phys. 154, 164102 (2021),
  [10.1063/5.0046852](https://doi.org/10.1063/5.0046852). AC0D, Eqs. 57-68.
- ORCA 7.0 manual, section 3.20.

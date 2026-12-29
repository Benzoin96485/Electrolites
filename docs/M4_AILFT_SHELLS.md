# Two-shell and extended-space ligand-field theory (AILFT)

This extends the [one-shell AILFT](M4_AILFT.md) (H14) in two directions:

- **Two shells.** The CASCI Hamiltonian of two shells of one atom, for example
  1s3d, 2p3d, 3d4s, 3d4p or 4f5d, is fitted to one-electron matrix elements and
  Slater-Condon parameters of both shells.
- **Extended active space (ESAILFT).** An active space with more orbitals than
  the shell is folded into the space of the shell. The one-shell model is then
  fitted to this effective Hamiltonian.

The code is [ailft_shells.py](../electrolites/ailft_shells.py).

## Usage

```python
from pyscf import gto, scf
from electrolites import ailft, ailft_shells, cas_xray

mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', basis='def2-svp', spin=2)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
one = ailft.ailft(mf, 8)                                  # 3d orbitals

mo, columns, n = ailft_shells.add_shell(mf, one, '2p')    # {'2p': ..., '3d': ...}, 14
r = ailft_shells.two_shell(mf, mo, columns, n, soc='exact')
f = r.casci
print(f.labels, f.v)                    # V over both shells, hartree
print(f.slater)                         # F0pp, F2pp, F0pd, F2pd, G1pd, G3pd, F0dd, ...
print(f.levels['3d'], f.energy_rms, f.undetermined, r.zeta)
```

`add_shell` finds the second shell among the canonical core or virtual
orbitals. The orbitals are not optimized for both shells. Orbitals of your own go to
`two_shell` directly, with the columns of each shell.

| Argument of `two_shell` | Meaning |
|---|---|
| `spins` | Included $S$ values, default all |
| `limits` | `{'2p': (4, 6)}` limits the electrons per shell. A list of such dictionaries gives blocks that do not couple |
| `fixed` | Parameters that are not fitted, as names or `{name: value}`. Default: every $F^0$. The NEVPT2 fit optimizes $F^0$ between the shells |
| `pt2='sc-nevpt2'` | Second fit with NEVPT2 energies, only for the complete space |
| `soc`, `occupations` | SOMF method for one $\zeta$ per shell, and the electrons per shell of its density |
| `backend='gpu'` | GPU integrals. The fit runs on the host |

**Core-hole states.** `from_manifold` fits the states of
[cas_xray](M4_CAS_XRAY.md) with its configurations (`'cvs'` or `'ras'`) and NEVPT2 shifts:

```python
m = cas_xray.states(mf, columns['2p'], columns['3d'], 8, {1: None, 0: None}, mo_coeff=mo)
f, orbitals = ailft_shells.from_manifold(m, '2p', '3d')
```

**Model Hamiltonian.** `model_integrals(v, slater, labels)` returns the integrals of a
ligand-field Hamiltonian. Any CI solver, for example
`ormas.ORMASSolver`, can use them for a multiplet calculation.

**Extended space.** `mo` has the core, the extended active and the virtual orbitals,
for example of a CASSCF with 3s, 3p and 3d (nine orbitals). The active orbitals
can be in any order and rotation:

```python
x = ailft_shells.esailft(mf, one, mo, 9, internal=4)      # 3s3p filled in the model
print(x.field.slater, x.bare.slater, x.outer_weight)
```

## Definition

**Model.** The repulsion integrals of orbitals $p,q,r,s$ in spherical shells are

$$ (pq|rs)_{LF} = \sum_k R^k(pq,rs) \frac{4\pi}{2k+1} \sum_m
\langle p|Y_{km}|q\rangle\langle r|Y_{km}|s\rangle . $$

$k$ runs over the values that both angular integrals allow. The independent radial
integrals of two shells a, b are

| Name | Integral | $k$ |
|---|---|---|
| `F0aa`, `F2aa`, ... | $F^k=R^k(aa,aa)$ | 0, 2, ..., $2l_a$ |
| `F0ab`, ... | $F^k=R^k(aa,bb)$ | 0, 2, ..., $2\min(l_a,l_b)$ |
| `G1ab`, ... | $G^k=R^k(ab,ab)$ | $\lvert l_a-l_b\rvert$, ..., $l_a+l_b$ |
| `R2aaab`, `R2abbb` | $R^k(aa,ab)$, $R^k(ab,bb)$ | only for even $l_a+l_b$, for example `R2sddd` |

$V$ is a full symmetric matrix, with the elements between the shells. The shell
with the smaller $l$ comes first. Two shells with equal $l$ have names such as
`G03d4d`.

**Fit.** As for one shell, the sum over the spins $S$ of
$\lVert H^S_{CI}-H^S_{LF}\rVert_F^2$ is minimal, and each multiplet counts
once. No spin functions are needed for this, because determinants with
projection $M$ contain each multiplet with $S\ge M$ once:

$$ \mathrm{tr}_S(X) = \mathrm{tr}_{M=S}(X) - \mathrm{tr}_{M=S+1}(X) . $$

The unknowns are the corrections to the projection of the integrals on the
model. This keeps core shells accurate. Parameters that the states
leave open are NaN and named in `undetermined`.

**F0.** With $N_a$ electrons in shell a and $n$ in total, the traces of $V$ and the $F^0$ enter
only through 1, $N_a$ and $N_a^2$. $F^0_{aa}$ and $F^0_{bb}$ can therefore never be
fitted together with $V$, and $F^0_{ab}$ only if three different $N_a$ occur.
By default all three are averages of the active integrals. NEVPT2 shifts
depend strongly on $N_a$. The NEVPT2 fit therefore optimizes $F^0_{ab}$.

**Spin-orbit constants.** Each shell with $l>0$ has its own $\zeta$, fitted as for one
shell. The default density has the occupations averaged over all included
states, which puts holes into a core shell. `occupations={'2p': 6, '3d': 8}`
gives the density of the valence states.

**Extended space.** The model space A has $n$ electrons in the shell, all internal
orbitals filled and all external orbitals empty. All other configurations
of the extended space are the outer space B. The default is the symmetric
effective Hamiltonian of second order in $H_{AB}$ (van Vleck), in the eigenvectors
$|I\rangle$ of $H_{AA}$:

$$ H^{eff}_{IJ} = E_I\delta_{IJ} - \tfrac12 \langle I|H_{AB}
\left[(H_{BB}-E_I)^{-1}+(H_{BB}-E_J)^{-1}\right]H_{BA}|J\rangle . $$

$H_{BB}$ is complete. Linear equations are solved with conjugate gradients. The
solver rejects nonpositive diagonal denominators and negative curvature
encountered in a solve. These checks do not rule out every possible intruder
in a part of B orthogonal to the right-hand side.
Each model eigenvalue is retained, even where the splitting is very small.
`method='partition'` expands this around the lowest energy $E_0$ of each spin:

$$ H^{eff}_{IJ} = E_I\delta_{IJ} - W_{IJ} - \tfrac12(E_I+E_J-2E_0)\,Q_{IJ}, $$

$$ W = H_{AB}(H_{BB}-E_0)^{-1}H_{BA}, \quad Q = H_{AB}(H_{BB}-E_0)^{-2}H_{BA} . $$

**Sign and scope of the correction.** Both methods retain the complete
$H_{BB}$ in [Rao et al., Eq. (10)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11688661/#eq10).
Their implementation in Eqs. (15)–(16) approximates it by its diagonal.
Their Eqs. (11)–(12) add a positive diagonal correction for $E_I>E_0$.
Section 3.15.17 of the ORCA 7.0 manual prints the same positive term.
The sign of the term actually used in ORCA remains unknown.

Here `partition` approximates the symmetric second-order resolvent about
$E_0$. With $R(E)=(H_{BB}-E I)^{-1}$, the derivative of the correction is

$$ \frac{d}{dE}[-H_{AB}R(E)H_{BA}]
   = -H_{AB}R(E)^2H_{BA}. $$

This is negative semidefinite, which fixes the minus sign of the linear
term for this expansion. The implementation also keeps off-diagonal
corrections. The V²⁺ comparison below separates the correction from the
effect of using a diagonal outer block. The active shell is the projection
of the one-shell orbitals into the larger space.

## Validation

**Free-ion symmetry.** For the Ni²⁺ control, ROHF selects two holes
within the five degenerate 3d orbitals. If the orbital optimization
starts directly from that reference, small residual splittings can
separate members of the same term at the 1e−8 Eh grouping threshold.
In one run the resulting fitted NEVPT2 levels split by more than
6e−4 Eh. The test starts the full CASSCF manifold from the angular
average of the converged Fock operator, then optimizes the orbitals
without a symmetry constraint. With one, two, four and eight BLAS
threads, seven repetitions each, the one-shell fitted 3d level
spread stayed below 4.1e−14 Eh and the independent two-shell tests
passed at the original tolerances. For molecules, angular averaging
can erase real ligand splittings and is not part of the default driver.

Run `python -m pytest tests/test_ailft_shells.py` for eleven CPU tests.
Use `python -m pytest tests/test_ailft_shells_gpu.py` for the integral comparison
and `python -m benchmarks.ailft_shells Ni_2p3d V_es` for the two ORCA checks.

- For sp, sd, pd, sf, pf, df and dd pairs of Gaussians the operators reproduce all
  libcint integrals to 1e-12. The parameters agree with radial quadrature to 1e-9 Eh.
- The s¹d¹ terms are split by $2G^2/5$. Random models of five
  shell pairs are recovered to 1e-10, and those defined by added matrices to 1e-9.
- For free Ni²⁺ with 1s3d, 2p3d, 3s3d, 3p3d, 3d4s and 3d4p the fit is exact (energy error below
  1e-8 Eh). The parameters agree with radial quadrature of the orbitals to
  2e-8 Eh. The 2p3d energies agree with PySCF's CASCI to 1e-8 Eh.
- With a filled 2p shell, and with one shell only, the results are those of the one-shell
  module (1e-9).
- For a bent NiF₂ the solution is a minimum. Rotations and phases inside each shell change
  nothing (1e-8). $V$ rotates with the molecule (1e-6 Eh).
- The fits of `from_manifold` and `two_shell` agree (1e-9). PySCF's FCI and the ORMAS solver
  give the energies of the fitted model.
- For V²⁺ with 3s3d4s both effective Hamiltonians agree with dense algebra over all
  determinants to 1e-8 Eh.
- `test_decoupled_outer_preserves_close_levels` checks a decoupled outer space
  and five model levels with successive gaps of 8e-9 Eh. Both methods retain
  the input energies to 1e-14 Eh. Previously the connected sequence of
  small gaps could cause all five levels to be replaced by their mean.
- `test_partition_response` takes symmetric differences of the exact Schur
  complement in a seven-orbital one-electron problem with a dense outer
  block. At steps 0.01 and 0.005 Eh the error decreases fourfold. The
  negative diagonal derivative agrees with the first-order outer weights
  to 2e-6.

By hand: for Pr³⁺ with 4f5d all 13 parameters agree with quadrature to 1e-13 Eh.
`backend='gpu'` agrees with the CPU for the bent NiF₂ (3p3d with $\zeta$, and ESAILFT with 3s3d)
to 2e-13 Eh on one A100.

### ORCA 7.0.0, two shells

[benchmarks/ailft_shells.py](../benchmarks/ailft_shells.py) compares with stored results,
[ailft_shells_orca7.json](../benchmarks/data/ailft_shells_orca7.json), and writes the inputs.
All cases are nonrelativistic with def2-SVP. NiW₂ is the [Ni(H₂O)₂]²⁺ of the one-shell document.

The CASCI Hamiltonian of a free ion has exactly the form of the model. ORCA still reports
fit errors, because it replaces $F^0_{dd}$ and $F^4_{dd}$ by the values of a
single Slater function with the exponent of $F^2_{dd}$. It then keeps them fixed.
Its output also contains the true $F^0$ of the integrals.

| Case | Energy RMS here (ORCA), cm⁻¹ | $F^0_{dd}$ here (ORCA), Eh | $F^4_{dd}$ here (ORCA), Eh |
|---|---|---|---|
| Ni²⁺ 1s3d | 0.0 (255.4) | 0.98097 (0.85576) | 0.28061 (0.29461) |
| Ni²⁺ 2p3d | 0.0 (194.9) | 0.98097 (0.85576) | 0.28061 (0.29461) |
| Ni²⁺ 3p3d | 0.0 (194.3) | 0.98097 (0.85576) | 0.28061 (0.29461) |
| Ni²⁺ 3d4s | 0.0 (493.4) | 0.98097 (0.80627) | 0.28061 (0.30182) |
| NiW₂ 2p3d | 267.2 (358.7) | 0.96436 (0.83683) | 0.27502 (0.28809) |

What agrees:

- The $F^0$ of the integrals to 3e-6 Eh for the ions (RI in ORCA) and 8e-6 Eh for NiW₂.
- $\zeta$ to 0.01 cm⁻¹ for the ions: 2p 86205.40, 3p 10853.94, 3d 692.86 (2p3d) cm⁻¹.
  For NiW₂ the differences are 0.24 (2p) and 0.02 (3d) cm⁻¹.
- With ORCA's fixed values, its fixed $V_{00}$, its orbitals and its counting of each off-diagonal
  element once in spin functions (`replay`), our code gives all other parameters and
  $V$ of all five cases to 1.3e-6 Eh ($F^0_{ss}$ of 1s3d: 2.6e-6).

So only the constraints and the counting differ. For free ions the unconstrained parameters are the
Slater integrals.

**NEVPT2.** The same constraints apply in ORCA. NiW₂ has no degenerate roots and is the clean case. With ORCA's
state corrections, relative to that of the lowest root, the `replay` agrees with ORCA's NEVPT2 parameters
and $V$ to 1.0e-6 Eh. This checks the fit. The corrections themselves are less certain:

- The 25 valence roots agree with ORCA to 1e-6 Eh.
- Those with 2p holes differ by up to 4e-3 (triplets) and 3.6e-2 Eh (singlets). ORCA warns of negative denominators
  for them, because perturbers with a filled 2p shell lie far below. One such singlet has a correction of
  −0.29 Eh and its neighbours −0.8 to −0.9 Eh.
- For the free ion, single roots change by up to 0.75 Eh with the orientation of degenerate roots. $F^2_{pd}$ varied
  between 0.19 and 0.36 Eh in repeated runs, and between 0.26 and 0.32 Eh with averaged corrections. $F^2_{dd}$, $F^4_{dd}$ and $F^2_{pp}$
  varied by less than 4e-3 Eh.
- With $F^0_{pd}$ fixed the energy error of the ion is 36500 cm⁻¹, and about 3600 to 5200 when it is
  optimized (ORCA: 3476). For NiW₂ it is 14972 (ORCA: 14827).

NEVPT2 parameters with a core shell are therefore not reliable, here and in ORCA.

### ORCA 7.0.0, extended space

V²⁺, orbitals of a CASSCF(11,9) with 3s3p3d, 10 quartets and 40 doublets.
The method described in the ORCA manual takes only the diagonal
of $H_{BB}$ in spin functions. Quartets, in cm⁻¹:

| Hamiltonian | ⁴P − ⁴F | Spread of the seven ⁴F levels |
|---|---:|---:|
| Exact CASCI of the extended space | 12672.3 | 0.00 |
| Model space only, here / ORCA | 14852.2 / 14852.2 | 0.00 / 0.22 |
| `van-vleck` | 12593.9 | 0.00 |
| `partition` | 12599.3 | 0.00 |
| $W$ without bias correction | 12882.7 | 0.00 |
| bias correction with the printed sign | 13166.1 | 0.00 |
| diagonal $H_{BB}$ in determinants, no bias correction, two runs | 12020.5 / 12001.5 | 57.63 / 46.79 |
| ORCA | 12010.8 | 362.0 |

The complete $H_{BB}$ keeps the spherical symmetry of the ion. The diagonal
approximation breaks it and depends on the choice of spin functions and
orbitals. Two runs of the same benchmark gave the two values shown above.
Both runs gave the same full-block results to the displayed precision.
`test_partition_response` rotates the outer block of the one-electron
example into its eigenbasis. Both full-block effective matrices stay
unchanged to 1e-12 Eh. The diagonal approximation applied in the original
basis changes the Schur complement by more than 1e-4 Eh (Frobenius norm).
We did not reproduce ORCA's effective matrix element by element. Its spin
functions and the sign of its bias correction are not established.

With quartets and doublets, B and C are 990.1 and 3673.2 cm⁻¹ without the outer space (ORCA
990.2 and 3673.2), 901.1 and 3198.0 with `van-vleck`, and 872.1 and 3355.6 in ORCA.
The fits have energy errors of 1669 (here) and 2087 cm⁻¹ (ORCA): the effective Hamiltonian
is not a two-electron operator, even for a free ion.

## Limits

- These interfaces cover one or two shells on one atom. A separate
  [three-shell fit](M4_AILFT_THREE.md) covers 1s2p3d. Ligand shells remain outside the model.
- The energies are fitted in given orbitals. There is no orbital optimization for two shells.
- `add_shell` and `esailft` do not support effective core potentials, because
  the shells are counted. `add_shell` also fails if the shell is spread over several canonical
  orbitals. This is common for virtual 4s, 4p and 5d in molecules.
- Check `shifts` before you use NEVPT2 parameters. SC-NEVPT2 is not available for the limited spaces of `two_shell`,
  where its reference would not be an eigenstate.
- NEVPT2 with ESAILFT, and $\zeta$ from an extended space, are not implemented.
- ESAILFT needs all determinants of the extended space. 3s3p3d is easy. 3s3p3d4d was not tried.
- X2C references are accepted without SOC and NEVPT2, but were not tested.
- ORCA's Slater exponents ("effective" $F^0$ after NEVPT2) are not implemented. They replace
  known integrals by a one-parameter model.
- 4f5d was not compared with ORCA.

## Sources

- S. V. Rao, D. Maganas, K. Sivalingam, M. Atanasov, F. Neese, *Inorg. Chem.* 63, 24672 (2024),
  [DOI 10.1021/acs.inorgchem.4c03893](https://doi.org/10.1021/acs.inorgchem.4c03893) (open access),
  [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11688661/),
  Eqs. (9)–(16) for partitioning and the diagonal approximation.
- ORCA 7.0 manual, sections 3.15.16 and 3.15.17.
- I. Shavitt, L. T. Redmon, *J. Chem. Phys.* 73, 5711 (1980),
  [DOI 10.1063/1.440050](https://doi.org/10.1063/1.440050), for canonical van Vleck theory.
  This is a historical reference. The working equations were checked in
  F. Neese, L. Lang and V. G. Chilkuri,
  [Effective Hamiltonians in Chemistry](https://www.cond-mat.de/events/correl20/manuscripts/neese.pdf#page=12)
  (2020), Eqs. (47)–(48). In the eigenbases of $H_{AA}$ and $H_{BB}$,
  Hermitizing the second-order Bloch matrix gives the average of the two
  state-specific resolvents used here.
- J. C. Slater, *Quantum Theory of Atomic Structure* (1960), and
  R. D. Cowan, *The Theory of Atomic Structure and Spectra* (1981), for $F^k$, $G^k$ and $R^k$.

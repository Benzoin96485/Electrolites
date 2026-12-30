# Three-shell ligand-field Hamiltonians (H14)

[ailft_three.py](../electrolites/ailft_three.py) fits a real, spin-free CASCI
Hamiltonian of one s, one p and one d shell on the same atom. The nine
orbitals are supplied by the caller. The fit includes all allowed spherical
two-electron transfers. A restricted space can hide some of them entirely.
The default remains spin-free. For optional spin-orbit matrices, fitted
constants and mixed levels see [three-shell SOC](M4_AILFT_THREE_SOC.md).
For prior [state-averaged orbital optimization](M4_AILFT_ORBITAL.md)
and its [ORCA 7.0.0 RAS controls](M4_AILFT_CAHF.md) see the separate
`ailft_orbital` entry point.

The [ORCA 7 CASSCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
§§3.15.16–17 describes one- and two-shell fits and the reduction of an
extended space to one shell. The present fit retains all three shells.
The separate [ORCA 7 utility](https://www.faccts.de/docs/orca/7.0/manual/contents/utilitiesvisualization/utilities.html)
§9.2.15, printed p. 1540, supports a *forward* 1s2p3d simulation.
This distinguishes the numerical comparison below from a comparison
of fitted parameters.

## Orbital input

```python
from pyscf import gto, scf
from electrolites import ailft, ailft_shells, ailft_three

mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
            basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-12)
one = ailft.ailft(mf, 8, conv_tol=1e-11)
mo, cols, ne = ailft_shells.add_shell(mf, one, '2p')
cols['1s'] = [0]  # the lowest core MO here is Ni 1s
x = ailft_three.three_shell(mf, mo, cols, ne+2, core_holes=1)
f = x.casci
print(f.rank, f.nparameter, f.undetermined)
print(f.slater, f.levels['3d'], f.matrix_rms, f.energy_rms)
print(f.combination({'V[1,1]': 1, 'V[2,2]': -1}))
```

The first unused columns of `mo` form the closed inactive core. Check the
chosen principal shells yourself. Each angular subspace is oriented
independently against the spherical AOs on `atom` (default 0). The
singular values in `x.metal_overlap` must all exceed or equal `min_overlap`
(default 0.5). Other labels such as 1s3p3d follow the same angular rules.
The active order is s, px, py, pz, dxy, dyz, dz², dxz, dx²−y². The fit
uses `x.h1` (including the core potential) and `x.h2` in hartree. Add
`x.ecore` to CI energies to include inactive electrons and nuclei.

- `fit(h1, h2, nelec)` takes the same active integrals directly, in chemists'
  order or PySCF packing. `spins` selects S values, by default all.
- `core_holes=1` enforces $8-N_s-N_p\le1$ in one coupled block, equivalent
  to `RAS(16:4 1/5/0 0)` for 16 electrons. `limits={'2p': (5, 6)}` bounds
  one occupation. A list of disjoint dictionaries specifies *uncoupled*
  blocks. `f.occupations` and `f.dimensions[S]` show the sectors retained.
- `model_integrals(v, slater)` and `spectrum(v, slater, nelec)` take a
  symmetric $9\times9$ field and a dictionary of radial parameters in
  any common energy unit. Missing radial integrals are zero.
  `spectrum` returns absolute active energies by S, once per multiplet.

## Angular and radial conventions

For real spherical harmonics define $C^k_m=\sqrt{4\pi/(2k+1)}Y_{km}$.
The interaction in the model is

$$
(pq|rs) = \sum_{km} R^k(pq,rs)
 \langle p|C^k_m|q\rangle \langle r|C^k_m|s\rangle .
$$

The radial kernel is $r_<^k/r_>^{k+1}$. Both pairs must independently
satisfy the triangle inequality and even parity of $\ell_i+\ell_j+k$.
Thus sp contributes to $k=1$, sd to $k=2$, pp to $k=0,2$, pd to $k=1,3$,
and dd to $k=0,2,4$. These rules leave 17 radial parameters.

| Pair structure | Parameters |
|---|---|
| Same shell | `F0ss F0pp F2pp F0dd F2dd F4dd` |
| Direct, $R^k(aa,bb)$ | `F0sp F0sd F0pd F2pd` |
| Exchange, $R^k(ab,ab)$ | `G1sp G2sd G1pd G3pd` |
| Other transfers | `R2sddd` = $R^2(sd,dd)$, `R1sppd` = $R^1(sp,pd)$, `R2sdpp` = $R^2(sd,pp)$ |

These are the pair factors and radial kernel in H. M. E. A. Elnaggar,
[*Resonant inelastic X-ray scattering of magnetite*](https://doi.org/10.33540/1025)
(2020), [printed p. 40, Eqs. (2.7)–(2.8)](https://research-portal.uu.nl/ws/portalfiles/portal/104109273/142564-elnaggarbnwdefdpr%20-%2061669077a2f8d.pdf#page=44).
The upper limit below Eq. (2.7) pairs 1 with 4 and 2 with 3. The angular
matrix elements in that equation pair 1 with 3 and 2 with 4. We use the
latter pairs and the [Gaunt identity](https://dlmf.nist.gov/34.3#E22)
with its [triangle conditions](https://dlmf.nist.gov/34.2#E1).
For example, taking the exchange bound in Eq. (2.11) literally would
exclude $G^2_{sd}$. Direct integration gives
$(s\,d_{z^2}|s\,d_{z^2})=G^2_{sd}/5$, which is nonzero.

## What the fit determines

The CI matrix is linear in the 45 independent elements of V and the 17
radial parameters. The least-squares construction follows
[Rao et al., Inorg. Chem. 63, 24674–24675 (2024), Eqs. (1)–(5)](https://doi.org/10.1021/acs.inorgchem.4c03893).
The design columns are unit-parameter Hamiltonians in a pure-S basis.
We minimize the sum of squared Frobenius norms over spin and occupation
blocks. The lower triangle receives weight $\sqrt{2}$ off diagonal.
This respects rotations of the spin-adapted basis. We use a QR factor
per block, stack the factors and solve by SVD. Singular values at or
below $10^{-11}\max(1,\sigma_{\max})$ count as zero.

The default fixes all six $F^0$ at their projection from the full orbital
integrals. `fixed` also accepts parameter names or a dictionary of explicit
values. With `fixed=()`, no parameters are held fixed. At fixed total
electron number N, each of the three identities
$N_a(N-1)=N_a(N_a-1)+\sum_{b\ne a}N_aN_b$ relates a shell center to the
monopoles. Even complete data cannot separate these changes.

| N = 16, both spins | Triplets | Singlets | Rank / free parameters |
|---|---:|---:|---:|
| Complete, all free | 36 | 45 | 59 / 62 |
| Complete, default constraints | 36 | 45 | 56 / 56 |
| At most one s+p hole | 30 | 35 | 52 / 56 |
| Same occupations in three uncoupled blocks | 30 | 35 | 28 / 56 |
| Filled s and p shells | 10 | 15 | 17 / 56 |

For the coupled one-hole space, `R1sppd` and `R2sdpp` vanish after
projection. `G1sp` and `F2pp` cannot be distinguished from combinations of
orbital centers. `R2sddd` is still measurable, but disappears when each
occupation is a separate block. `f.v` and `f.slater` report NaN for
nonunique entries. `f.levels` can still report eigenvalues of a traceless
block. `f.nullspace` contains orthonormal rows in `f.parameter_order`
with zeros for fixed entries. `f.combination` tests a linear combination
against all these directions. For example, $F^0_{ss}+F^0_{dd}-2F^0_{sd}$
is identifiable in the complete space with all parameters free.

`f.representative` is the parameter vector obtained with a minimum-norm
change from the input field and projected radial integrals after applying
any constraints. The integrals from `f.representative_integrals()` reproduce
the fitted matrices. Values along null directions cannot be inferred
from this fit or safely extrapolated to another occupation space.

- `matrix_rms` divides the error norm by $\sqrt{\sum_b d_b^2}$ for pure-spin
  block dimensions $d_b$. `residual` divides it by the reference norm
  after removing the starting monopoles. Large core orbital energies can
  make that ratio very small.
- `energy_rms` compares energies sorted within matching blocks after
  subtracting the respective global minima. It divides the error norm by
  $\sqrt{\max(1,\sum_b d_b-1)}$. This is a diagnostic of the matrix fit.
  `energies=False` skips diagonalization.

## Independent checks

[CPU tests](../tests/test_ailft_three.py) compute the 17 radial factors
for three normalized Gaussian primitives with exponents 4.7, 1.8 and
0.63. Substitution $r_< = u r_>$ leaves a one-dimensional integral after
analytical integration over $r_>$. Reconstruction agrees with all $9^4$
libcint integrals to $10^{-12}$ Eh. Analytic angular checks include the
opposite signs of $(s\,p_z|p_z\,d_{z^2})$ and $(s\,p_x|p_x\,d_{z^2})$.

A separate two-particle Hamiltonian uses Kronecker sums of the one-electron
matrix and the permuted Coulomb tensor. For two holes, the one-electron
matrix becomes $-h-2J+K$ plus the filled-shell energy as a scalar.
Symmetric and antisymmetric products give singlets and triplets.
Direct least squares on *all* entries, with a deliberately nonspherical
target, verifies ranks, null directions, eigenvalues and residuals.
Freezing 1s and 2p analytically recovers the [single-shell fit](M4_AILFT.md).
An additional 12-electron test separates the $d^4$ and one-hole $d^5$
multiplets for $S=0,1,2,3$ by independent determinant counts.

## ORCA 7.0.0 forward CI and the dd monopole

[The benchmark](../benchmarks/ailft_three.py) contains the parameters of
the Ni(II) template generated by `orca_lft atom -atno28 -1s2p3d_case`,
a synthetic field with four off-diagonal elements, and isolated radial
controls. All 16 three-shell `orca_lft calc.lft.inp -sim` runs printed both complete
spin sectors before failing in a subsequent dipole step with
`BLAS_Trace: INPUT DIMENSIONS A=0,0 B=9,9`. The error also occurred on
the unedited template, with `DoABS false`, with that line removed and with
`DoXES true` instead. A zero process exit status did not guarantee
success. The main driver `orca calc.lft.inp` produced the same energies
and subsequent failure for `orig`, `p_only` and `dd`. The
[stored data](../benchmarks/data/ailft_three_orca7.json)
cover 1,232 three-shell spin-free CI energies plus 110 two-shell
control energies. The extractor checks the echoed
radial and field parameters, both multiplicities, and every root index.

**Observation.** In four pairs of runs, changing only `F0dd` left
every printed absolute energy unchanged. The utility echoed the changed
values. Relative to an interaction-free diagonal model, raising `F0pp`,
`F0ss` and `F0pd` individually by 1 eV changed at least one root by
15, 1 and 60 eV, respectively. The three isolated terms `R1sppd`,
`R2sdpp` and `R2sddd` changed roots by up to 0.126586, 0.001219 and
0.001740 eV. These controls distinguish the dd result from generic failure
to read the radial parameters.

| 16-electron paired cases | Change to `F0dd` (eV) | Roots per run | Largest gap error with the specified nonzero `F0dd` (eV) |
|---|---:|---:|---:|
| `orig`, Ni template, one hole allowed | 0 → 23.31 | 65 | 186.480 |
| `ras`, synthetic diagonal field, one hole allowed | 0 → 5.6 | 65 | 44.515 |
| `all`, synthetic coupled field, full CI | 0 → 5.6 | 81 | 92.720 |
| `dd`, isolated monopole, full CI | 0 → 1 | 81 | 17.000 |

**Two-shell control.** In the same executable we also tested
`-atno28 -2p3d_case` with just `F0dd` set to 0 and 1 eV. These runs
requested 25 triplets and 30 singlets of the complete 14-electron CI.
All roots shifted by 28 to 36 eV. Fixing the spectator 1s shell at two
electrons with zero energy and zero couplings reproduces these 110 roots
within 1.35e−9 eV *with* the specified dd integral. Setting it to zero
in both runs instead misses up to 36 eV. Both runs also failed later at
the dipole step with dimensions 0×0 and 8×8.

**Interpretation.** A d-shell monopole contributes
$N_d(N_d-1)F^0_{dd}/2$. In the last row its eigenvalues must be 28, 36
and 45 eV for $d^8,d^9,d^{10}$. A common zero of energy cannot remove
the 17 eV difference. In the first row the monopole change between
$d^8$ and $d^9$ is $8\times23.31=186.48$ eV. In a diagnostic replay
setting *only* `F0dd` to zero gives a maximum absolute deviation of
$1.36\times10^{-9}$ eV across the 16 three-shell inputs. This is consistent with
omission of this term in the tested forward CI path. The source of the
behavior is unknown. The fit and forward model here include the physical
monopole. These findings do not assess ORCA's CASSCF AILFT extraction,
SOC, or any spectrum.

The comparison uses triplets followed by singlets, the printed absolute
energies in hartree (10 decimals), and ORCA's conversion of 27.2113834 eV
per hartree. As a unit check the noninteracting singlet ground energy is
$2\sum_i V_{ii}-2\max_i V_{ii}=346.7$ eV. The printed value is
12.7409913309 Eh. Substituting a newer conversion constant would exceed
the printing precision.

## Orbital benchmarks and scope

Both cases use def2-SVP and the [one-shell benchmark](../benchmarks/ailft.py)
for the initial $d^8$ optimization. The same orbitals go to the host and
device for the 16-electron fits. The table gives actual fit errors in Eh.

| System | Allowed s+p holes | Matrix RMS | Energy RMS |
|---|---:|---:|---:|
| Ni²⁺ | 2 | 1.50e−9 | 2.96e−9 |
| Ni²⁺ | 1 | 6.04e−10 | 3.03e−9 |
| [Ni(H₂O)₂]²⁺ | 2 | 1.56438e−3 | 1.27388e−3 |
| [Ni(H₂O)₂]²⁺ | 1 | 2.50276e−4 | 1.28178e−3 |

The ligand environment breaks spherical symmetry of the orbital
integrals. The complex has appreciable multiplet errors even though
its relative matrix residual is only $8.09\times10^{-6}$ in the full
space. Report both RMS errors. The full free-ion fit gives `R1sppd`,
`R2sdpp` and `R2sddd` of 0.183768, 0.059170 and 0.004218 Eh in the
chosen orbital phases.

With `backend='gpu'` the active integral transformation, QR and multiplet
diagonalization run on the device. Construction of the spin-adapted CI
matrices and the small final SVD run on the host. Comparing CPU with both
A100-SXM4-40GB and A100-SXM4-80GB for exact integrals gave maximum differences
below $3.7\times10^{-12}$ Eh for the active integrals, identifiable V
elements and CI energies within each run. The table uses the second run.
Small free-ion residuals vary with the initial orbital optimization.
[Device tests](../tests/test_ailft_three_gpu.py) cover a wide fit with 17
electrons, a restricted 12-electron fit and NiF₂ with both exact and
Weigend density-fitted integrals.

The default `dense_limit=2000` caps determinants per occupation block and
fixed spin projection before spin adaptation. The 12-electron one-hole
example has 900 determinants at $M=0$. The complete space at the same
N has 7,056 and exceeds the default. Memory grows quadratically with
sector size. This implementation covers all-electron nonrelativistic
molecular references with real spherical orbitals and no point-group
symmetry. Ligand shells and dynamical correlation remain open.
[Electric absorption](M4_AILFT_INTENSITIES.md) compares E1 and E2
strengths before and after the fit in a single coupled block.

## Reproduction

Run from the repository root with the package on `PYTHONPATH`.

```bash
python -m pytest -q tests/test_ailft_three.py tests/test_ailft_three_gpu.py
python -m benchmarks.ailft_three
python -m benchmarks.ailft_three --systems --gpu
```

To regenerate the external data, use an empty scratch directory and an
installed ORCA 7.0.0. Inspect the complete logs even after a zero exit
code. The final command writes to scratch and compares those roots.

```bash
work=$(mktemp -d "$SCRATCH/three-shell.XXXXXXXX")
python -m benchmarks.ailft_three --decks "$work"
for job in "$work"/*; do
    (cd "$job" && orca_lft calc.lft.inp -sim > calc.out 2>&1)
done
python -m benchmarks.ailft_three --extract "$work" --data "$work/roots.json"
```

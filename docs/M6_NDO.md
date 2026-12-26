# A12 · CNDO, INDO and ZINDO

`electrolites.ndo.NDO` implements the `/1`, `/2` and `/S` parameterizations
of each family. The model treats only the valence electrons explicitly.
The reported total energy is the electronic energy plus ionic repulsion
in hartree. It has no heat-of-formation offset. The calculation runs without
an ORCA installation. See also [MNDO, AM1 and PM3](M6_NDDO.md) and
[ZNDDO](M6_ZNDDO.md).

```python
from pyscf import gto
from electrolites.ndo import NDO

mol = gto.M(atom='O 0 0 0; H .961 0 .02; H -.26 .904 .03',
            basis='sto-3g', unit='Angstrom', verbose=0)
ground = NDO(mol, 'INDO/2').run()
print(ground.e_tot, ground.gradient(), ground.charges())
print(ground.mp2().e_corr, ground.stability(spin_breaking=True).curvature)

spectroscopic = NDO(mol, 'ZINDO/S').run()
singlets = spectroscopic.cis(4)
triplets = spectroscopic.cis(4, singlet=False)
print(singlets.energies, singlets.transition_dipoles, singlets.oscillator_strengths)
print(triplets.energies, triplets.spin_square)
```

The geometry, atomic numbers, total charge and spin come from the PySCF
molecule. The SCF uses a separate orthonormal valence basis and ignores
the molecule's Gaussian orbitals. Supply a nonperiodic molecule without
pseudopotentials, ghosts or ECPs. A nonzero spin selects UHF automatically.
For broken symmetry at zero spin, set `unrestricted=True` and pass
spin-resolved initial densities. `reset(mol)` clears old orbital and
integral data after a geometry change. `backend='gpu'` moves SCF, orbital
transforms and response diagonalization to CuPy. Construction of two-centre
integrals, Cartesian gradient assembly and spin diagnostics use host arrays.

**Use spectroscopic models for spectra.** Even an exact derivative of
the `/S` model does not establish a physically suitable potential for
optimizing geometries. See the warning on nuclear repulsion in the
[ORCA 7 manual, section 3.5.1](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html).

## Parameters and Hamiltonian

The [CNDO](https://doi.org/10.1063/1.1701476),
[INDO](https://doi.org/10.1063/1.1712233) and
[transition-metal spectroscopy](https://doi.org/10.1021/ja00522a025)
papers describe the underlying model families. This implementation targets
the ORCA 7.0.0 parameter choices. The numbers in
[the atomic tables](../electrolites/_ndo_parameters.py) use the reported
`SLATER BASIS SET` and `Parameters for Element` data, including their
printed precision. They were read from single-point settings, independently
of molecular energy fits. To inspect them, use `PrintBasis` and
`%method Method ZINDO_S end`, substituting the desired family and version.
Energy parameters use 27.2113834 eV/Eh. The replay converts deck coordinates
with 0.5291772083 Å/bohr so the physical inputs agree. In application code
the driver always takes its bohr coordinates directly from `mol`.

| Elements | Available variants |
|---|---|
| H, Li–F, Na–Cl, Sc–Zn, Br, Y–Cd | All nine |
| Ca | `/S` only |
| I | `/1` and `/2` only |

Transition metals use s, p and five real d functions, with a two-term
Slater contraction for d except on Zn. The internal AO order per centre is
s, x, y, z, xy, yz, z², xz, x²−y². Iodine uses a two-term s contraction.
The integer valence $Z_A$ determines the electron count and ion–ion energy
$\sum_{A<B}Z_A Z_B/R_{AB}$. Effective shell populations $n^0$ determine
electron–ion attraction and are allowed to be noninteger. The two roles
must be kept separate, especially for [Y and Zr](#electron-count-on-y-and-zr).

For orbitals $\mu$ on A and $\nu$ on B, $A\ne B$, the core Hamiltonian has

$$
 h_{\mu\mu}=U_\mu-\sum_{\nu\notin A}n^0_\nu\gamma_{\mu\nu},
 \qquad
 h_{\mu\nu}=-\tfrac12(\beta_\mu+\beta_\nu)
 \sum_{m=0}^{\min(l_\mu,l_\nu)} k_{l_\mu l_\nu m} S^{(m)}_{\mu\nu}.
$$

The $\beta$ values follow the positive convention of the
[manual, Table 3.25](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html).
An exception in the reported parameters is Ca in the spectroscopic
variants, where both s and p use −2 eV. The sign is retained, including
when repeating these values in a parameter override.
The radial Slater overlaps use prolate spheroidal coordinates. Analytic
derivatives include the changes of the σ, π and δ projectors. Rotations
of complete transverse subspaces avoid a singular local axis on a linear
molecule. `/1` and `/2` integrate spherical Slater charge distributions for
$\gamma$. `/S` uses the spectroscopic on-site Coulomb parameters and the
interpolation given [below](#reported-spectroscopic-gradients). The extra
one-centre INDO terms are Slater–Condon angular integrals evaluated by
exact polynomial quadrature for these shells. Only monopoles survive in
CNDO. The resulting Fock matrices need one $N_\mathrm{AO}^2$ monopole
table and small element-local tensors. The production implementation
does not store four unrestricted AO indices.

### Options corresponding to the parameter block

```python
custom = NDO(mol, 'INDO/S', parameters={'O': {'us': -90., 'betap': 16.,
                                                'nzp': 2, 'zp2': 1.8,
                                                'cp1': .65, 'cp2': .38}},
             interaction_factors={'SP_SIGMA': .97, 'PP_PI': .59}, fgamma=1.2)
print(custom.kernel())
```

Keys are case-insensitive within each element and the molecular factor
mapping. Only parameters present in the requested model can be set.

| Input | Meaning |
|---|---|
| `us`, `up`, `ud`, `betas`, `betap`, `betad` | Diagonal and resonance parameters in eV |
| `ns`, `np`, `nd` | Effective occupations, bounded by shell capacity |
| `nzs`, `zs1`, `cs1`, `zs2`, `cs2` and p/d analogues | One or two primitives, exponents in bohr⁻¹ and real coefficients. Supply both new entries when adding a primitive. |
| `gss`, `gsp`, `gpp`, `gsd`, `gpd`, `gdd` | Spectroscopic Coulomb parameters in eV |
| `g1sp`, `f2pp`, `g2sd`, `f2pd`, `g1pd`, `g3pd`, `f2dd`, `f4dd` | INDO/ZINDO Slater–Condon terms in eV |
| `SS_SIGMA`, `SP_SIGMA`, `SD_SIGMA`, `PP_SIGMA`, `PD_SIGMA`, `DD_SIGMA` | σ channels of `interaction_factors` |
| `PP_PI`, `PD_PI`, `DD_PI`, `DD_DELTA` | π and δ channels |

Molecular factors apply in both bond orientations. Defaults are one,
except `PP_PI=0.585` for all `/S` methods and `PP_SIGMA=1.267` for
INDO/S and ZINDO/S. The shorthand `pp_pi` and `pp_sigma` cannot duplicate
entries in the mapping. `fgamma` applies only to the `/S` methods.

The coefficients are used as entered. A single STO on both atoms gives
a unit-charge interatomic $\gamma$ even after changing a coefficient.
A coefficient $c$ on both H atoms multiplies the resonance term by $c^2$
and the one-centre repulsion by $c^4$. These powers follow independently
from the CNDO/1 and INDO/2 H₂ calculations at $c=0.8,1.3$. The charge of
a contracted STO includes cross terms. Arbitrary user-supplied contractions
can change the large-distance charge normalization. No renormalization is
applied silently.


## SCF states and correlated properties

`mf.kernel()` fills the lowest orbitals of the trial Fock operator. Joint
spin DIIS uses the commutator in the orthogonal metric. For `/1` or `/2`
with d shells, the default history holds 18 vectors. In INDO/2 RhH a
ten-vector extrapolation on an A100 still had a residual of $2.51\times
10^{-9}$ after 150 steps with the printed initial orbitals. Eighteen
vectors reached the $10^{-9}$ criterion in 21 steps.

A zero commutator alone allows inverted occupations. On a ZINDO/1 Fe²⁺
quintet the previous stopping rule once accepted such a solution, with
a gap of −1.59638 Eh and an energy 4.85728 Eh above the reference. The
driver diagonalizes the physical Fock matrix within each subspace and
checks the gap before accepting ordinary convergence. Nonzero
`level_shift` can stabilize another stationary point. `scf_summary`
always reports the unshifted gaps. To follow a specific determinant,
use `mf.kernel(dm0, mom=True)` with a valence density. This ranks the
projection of each trial orbital on the previous occupied space. Initial
fractional occupations are rejected in this mode. An overlap-tracked
state need not be the lowest solution.

- `mf.stability()` returns the smallest real occupied–virtual energy
  curvature and a normalized rotation. `spin_breaking=True` uses the
  RHF triplet channel. `mode.perturbed_density(mf, angle=.1)` gives a
  possible new starting point. Complex and spin-flip rotations are outside
  this check. Tests compare with the actual energy along an exponential
  rotation and explicitly lower the energy of stretched H₂.
- `mf.cis(nroots, frozen=0, nvir=None)` uses spin-adapted singlets or
  triplets for RHF and both spin-conserving sectors for UHF. A single
  integer `frozen` counts occupied orbitals per spin. `nvir` caps each
  virtual block. Negative eigenvalues remain visible with zero absorption
  strength. The energy array is in Eh, transition dipoles in atomic units.
  Oscillator strengths are dimensionless. UHF $\langle S^2\rangle$
  follows from the norm of the spin-raised state, including its double
  excitations. Individual roots inside a degenerate multiplet can rotate.
- The default `dipole='gaussian'` contracts valence coefficients with
  length integrals in the [Stewart three-Gaussian
  fits](https://doi.org/10.1063/1.1672702) using the centre of mass as
  origin. The radial first moment sets the effective Slater exponent.
  [Tabulated exponents and coefficients](https://github.com/grimme-lab/xtb/blob/main/src/slater.f90)
  are used separately for s, p and d. This dipole approximation has no
  effect on the excitation energies. `'lowdin'` orthogonalizes this
  auxiliary basis first. `'ndo'` keeps the one-centre Slater integrals
  and site positions only.
- `mf.mp2()` returns the unscaled canonical MP2 energy, with separate
  same- and opposite-spin terms. UHF accepts separate `(alpha, beta)` counts
  for `frozen` and `nvir` in addition to common per-spin counts.
  Nonpositive or near-zero denominators are rejected. Using a conventional
  correlation model on a fitted Hamiltonian can double-count correlation.
- [`mf.mp2_gradient()`](M6_NDO_MP2_GRAD.md) returns total and correlation
  gradients, the relaxed density correction and response diagnostics for
  a stable canonical reference. The optional `solver='davidson'` avoids a
  dense orbital Hessian. Doubles remain in core.
- `mf.gradient()` is the analytic Cartesian SCF derivative in Eh/bohr.
  There is no metric derivative in this basis. Gradients contain the
  orbital populations, the same-spin exchange density, the analytic
  derivatives of the resonance and Coulomb terms, and ionic repulsion.
- [`mf.cis_gradient(root=1)`](M6_NDO_CIS_GRAD.md) differentiates a
  positive, isolated CIS root and includes orbital relaxation. The root
  number starts at one within the requested spin sector. The result
  includes a total gradient and a separate excitation-energy derivative.

The reference implementation stores a dense CIS or stability matrix and
solves the whole requested space. MP2 transforms occupied–virtual blocks.
The corresponding memory estimates are checked against `mf.max_memory`.
These interfaces apply to [MNDO, AM1, PM3](M6_NDDO.md) and
[ZNDDO/1 and /2](M6_ZNDDO.md) as well.

## Independent checks and ORCA 7.0.0 observations

The [integral and SCF tests](../tests/test_ndo.py) compare the Slater
monopoles with numerical radial/polar integration. They check rigid
rotation, gradients at fixed and relaxed density, spin and charge, and
dense AO contractions. The [post-SCF tests](../tests/test_ndo_post.py)
construct an independent determinant Hamiltonian with PySCF FCI. Its
singles blocks, spin action and reference-to-double couplings check CIS,
$\langle S^2\rangle$ and MP2 for the restricted and unrestricted paths.
The [periodic-table tests](../tests/test_ndo_periodic.py) also check
fourth- and fifth-shell directional derivatives. No ORCA energies enter
these independent checks.

The three files contain **819 input decks** including displacement
pairs, unsuccessful calculations and runs that print settings only.
A same-state comparison with an archived occupied space uses QR and
maximum overlap with subsequent SCF relaxation. This controls
metastability and does not measure the robustness of an atomic guess.

| Observation | Count | Maximum absolute difference |
|---|---:|---:|
| Main single points, 12 using printed occupied orbitals | 154 | 6.74 µEh |
| Explicit equal-parameter single points | 16 | 0.612 µEh |
| Main assigned CIS energies from 69 inputs | 1032 roots | 3.19 µEh |
| Main oscillator strengths summed within unresolved groups | 135 spin blocks | 0.0000453 |
| Converged same-state Ca, I and 4d checks | 104 of 161 | 4.94 µEh |
| Assigned CIS energies from 44 additional inputs | 1122 roots | 3.64 µEh |
| Additional summed oscillator strengths | complete groups | 0.000342 |
| [Interaction factors and basis changes](../tests/test_ndo_custom.py) | 72 | 3.76 µEh |

The 161 include 21 unconverged and 36 electron-parity failures. All 104
converged entries retain the occupied orbitals. The `heavy1`,
`heavy1q` and `heavy1d` groups give 50, 34 and 20 energies, respectively.
The 24 extra `NoIter` decks isolate the electron-count issue below. The
energy statistics for assigned CIS roots above exclude **no** shifted
energies by tolerance. Explicit skipped-root or one-to-one matching rules
in [the replay](../benchmarks/ndo.py) separate differences of root set
from energies of common states. The unreassigned differences are reported
below and enforced by regression tests. Strengths are summed in energy
groups separated by at least $10^{-5}$ Eh, omitting incomplete final groups
and calculations with a mismatched set. The largest additional strength
difference comes from an eight-root INDO/2 ZrH₄ calculation.

### Reported spectroscopic gradients

The [primary archive](../benchmarks/data/ndo.json) contains 168 new SCF
calculations for 28 Cartesian components at $h=0.01,0.002,0.001$ bohr
on both sides of each geometry. Of these, all 14 spectroscopic components
have **opposite signs** in ORCA's reported `EnGrad` and its own energy
differences. The printed gradient comes from the reference geometry.
The three central quotients below use only independently recomputed ORCA
total energies. All values are in Eh/bohr.

| ZINDO/S component | Printed | 0.01 | 0.002 | 0.001 | Native analytic |
|---|---:|---:|---:|---:|---:|
| H₂, second H z | +0.61067485 | −0.09936601 | −0.09933826 | −0.09933739 | −0.09933710 |
| Water, first H x | +0.90835354 | −0.95201673 | −0.95195596 | −0.95195406 | −0.95195345 |
| CO, O z | +1.63124057 | −3.14462473 | −3.14450912 | −3.14450551 | −3.14450462 |
| NH₂ doublet, first H x | +0.72513517 | −0.66739324 | −0.66735232 | −0.66735104 | −0.66735071 |
| CuH, H z | +0.36164364 | −0.86376588 | −0.86374843 | −0.86374788 | −0.86374747 |

The last two steps permit Richardson extrapolation. Across all 28
components this agrees with the analytic gradient within $7\times10^{-7}$
Eh/bohr. In the 14 `/1` and `/2` controls, a frozen-density central
quotient with step 0.01 bohr reproduces the reported gradient within
$10^{-6}$ Eh/bohr. In the 14 `/S` cases this requires a different
interatomic kernel. Write $V=27.2113834$, $R$ in bohr, $f$ for `FGamma`
and $g_A,g_B$ for the numerical on-site Coulomb parameters **in eV**.
The two functions that distinguish the observations are

$$
 \gamma_E=\frac{f}{R+2fV/(g_A+g_B)},\qquad
 \gamma_{\rm diagnostic}=\frac{f}{R+2/(g_A+g_B)} .
$$

The energy uses the first. Substituting just the second into the
frozen-density finite difference reproduces the printed gradient in the
spectroscopic controls as well. This is evidence for a scale inconsistency
between the two paths. It does not identify the exact internal code.

A further **72** H₂, H₂⁺ and H₂⁻ controls admit an independent closed
form. With charge $q=-1,0,1$, $t=1.2R$, $S=e^{-t}(1+t+t^2/3)$,
$U=-13.06$ eV, and on-site $g$ and $\beta$ in eV,

$$
 E_q=\frac1R + \frac{(2-q)U-(2-|q|)\beta S+(1-q)g/2}{V}
       - c_q\gamma,\quad c_0=1.5,\quad c_{-1}=c_{+1}=1 .
$$

The first 48 vary $f=0.7,1,1.2,1.8$, $R=1.4,2.3$ and
$\beta=12,18$. An additional 24 vary $f=0.883,1.31$, $R=1.72,2.68$
and $g=5.33,24.8$. The energy expression matches to $4.97\times10^{-13}$
Eh using $\gamma_E$. The 0.01 bohr quotient with the diagnostic
kernel matches the printed component to $4.80\times10^{-13}$ Eh/bohr.
[Regression checks](../tests/test_ndo_archive.py) keep this alternative
analysis separate from the production Hamiltonian.

### Electron count on Y and Zr

The [24 `NoIter` controls](../benchmarks/data/ndo_periodic.json) use
INDO/2 and ZINDO/S without SCF or root selection. For neutral isolated Y
and Zr the default `NEL` is 2 and 3, respectively. Compare this with
atomic numbers 39 and 40, a krypton core and the reported effective shell
populations $1.901+1.0825=2.9835$ and $1.8693+2.1303=3.9996$. For the
neutral dimers with atoms at the origin and (0.02, 0.10, 2.72) Å
both methods give the same counts and nuclear energies.

| Input | Y₂ NEL | Y₂ $E_\mathrm{nuc}$, Eh | Zr₂ NEL | Zr₂ $E_\mathrm{nuc}$, Eh |
|---|---:|---:|---:|---:|
| Default | 4 | 0.7776553901 | 6 | 1.7497246278 |
| Increase $n_s+n_d$ just beyond the integer via `P[Z,32]` | 4 | 0.7776553901 | 6 | 1.7497246278 |
| Set `P[39,29] 3` or `P[40,29] 4` | 6 | 1.7497246278 | 8 | 3.1106215605 |

The ratios $4/9$ and $9/16$ match the squared ionic charges in
$Z_A Z_B/R$. The missing electron per atom affects total charge accounting,
spin parity and nuclear repulsion. Changing the shell population alone has
no effect on this count. Truncation of the default population is consistent
with the data, but a separate table entry could have the same effect.
The native driver uses integer valences 3 and 4 while retaining the printed
effective populations in the attraction. To compare the same electron
count, set parameter 29 explicitly in the ORCA input.

### CIS root sets

A four-root ORCA INDO/2 ethylene calculation omits a singlet near
0.471595 Eh and a triplet at 0.434997 Eh. A four-root CNDO/S formaldehyde
calculation omits a singlet at 0.283775 Eh. They reappear for eight and
twelve requested roots. For ZrH₄, the table compares the ORCA-only
`NRoots 8` and `28` energies for the same root numbers. All first 16
energies at `NRoots 16` match the `28` results to printed precision.

| ZrH₄ method | Multiplicity | Changed root numbers | Difference, eV |
|---|---:|---|---:|
| CNDO/2 | 1 | 7, 8 | +0.017847 |
| CNDO/2 | 3 | 3, 4 | +0.891980 |
| ZINDO/1 | 1 | 8 | +0.040779 |
| ZINDO/1 | 3 | 7 | +0.008377 |

Full valence CIS reproduces the 28-root results within 4 µEh. This
demonstrates a root-set issue on the specified inputs. Comparing only
the nearest returned energies or assuming every group of eight comprises
the lowest eight would hide the discrepancy.

### MP2 program termination

The [manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
describes `DoMP2 true` for these Hamiltonians. In 35 extended decks and
four minimal AM1 and ZINDO/1 water and NH₂ inputs, the local ORCA 7.0.0
AVX2 executable stopped in LEANSCF with `cannot recover matrix(calc.SP12.tmp)`.
The minimal water case is

```text
%method Method AM1 DoMP2 true end
* xyz 0 1
O 0 0 0
H .961 0 .02
H -.26 .904 .03
*
```

The original archive retains these failures. In a [paired repeat](M6_NDO_MP2_GRAD.md#orca-700-printing-controls)
all 39 stopped at the same point. Adding only `%output Print[P_Loewdin] 0 end`
let all 39 finish and supplied external MP2 energies. The independent
determinant checks remain in place. Use energy differences for comparison
with a [valence MP2 gradient](M6_NDO_MP2_GRAD.md#orca-700-engrad-discrepancy).
Direct `EnGrad` disagreed with the same program's energy derivatives in all
42 tight probes.

## Reproduction

Run from the repository root. The three replays require PySCF, NumPy and
SciPy. Add `--backend gpu` to use CUDA with CuPy. The
[GPU regression tests](../tests/test_ndo_gpu.py) require a CUDA device.

```bash
python -m pytest -q tests/test_ndo*.py tests/test_nddo.py tests/test_znddo.py
for dataset in ndo ndo_periodic ndo_custom; do
    python benchmarks/ndo.py --data "benchmarks/data/$dataset.json"
done
```

To produce a new copy, choose a dataset and use a separate scratch
directory. The failed cases are intentional. Input echo, version,
energy consistency and failure signatures are checked during extraction.
Inspect reruns with a changed failure classification before treating
them as new reference points.

```bash
dataset=ndo
work=$(mktemp -d "$SCRATCH/ndo.XXXXXXXX")
file="benchmarks/data/$dataset.json"
python benchmarks/ndo.py --data "$file" --inputs "$work"
for deck in "$work"/*/*/calc.inp "$work"/*/*/*/calc.inp; do
    test -f "$deck" || continue
    (cd "$(dirname "$deck")" && "$ORCA_PATH/orca" calc.inp >calc.out 2>&1) ||
        printf 'Inspect %s\n' "$deck"
done
python benchmarks/ndo.py --data "$file" --extract "$work" --output "$work/new.json"
python benchmarks/ndo.py --data "$work/new.json"
```

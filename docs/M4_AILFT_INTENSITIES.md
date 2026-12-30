# Three-shell electric absorption (H14)

[`ailft_intensities`](../electrolites/ailft_intensities.py) computes
length-gauge absorption for a coupled s+p+d space. The same three orbital
shells can carry excitation out of either of the two lower shells. The
reference and fitted calculations share the electric operators, so a
difference in intensity tests the Hamiltonian fit. Both include all
magnetic sublevels of each selected spin. Spin-orbit coupling (SOC) can
mix these states.

## A fixed orbital frame

```python
import numpy as np
from benchmarks.ailft_intensities import atom
from electrolites import ailft_three as three
from electrolites import ailft_intensities as xas

mf, mo, columns = atom(inner=True)   # archived Ni2+ 1s, 2p, 3d columns
field = three.three_shell(mf, mo, columns, 16, core_holes=1, soc="exact")
pair = xas.molecular(mf.mol, field, origin=mf.mol.atom_coord(0),
                     initial=45, temperature=300.)
for key, lines in pair.items():
    print(key, lines["f_length"].sum(), lines["f_quadrupole_length"].sum())
    groups = xas.group_lines(lines, tol_ev=1.e-6)
    k = np.argmax(groups["f_length"])
    print(groups["energy_ev"][k], groups["final_occupations"][k])

beam = xas.polarized(pair["fitted"], [0, 0, 1], np.array([1, 1j, 0])/np.sqrt(2))
grid = np.linspace(0., 1200., 12001)
spectrum = xas.spectrum(beam, grid, model="electric", fwhm_ev=1.)
```

Supply real all-electron orbitals as in
[the three-shell fit](M4_AILFT_THREE.md), optionally after
[restricted orbital optimization](M4_AILFT_ORBITAL.md). Use the molecule
that supplied the integrals. The projection checks electron count and
orthonormality, which alone cannot establish the identity of a molecule.
`molecular` takes the oriented orbitals stored on the field. The
`reference` Hamiltonian uses its actual CASCI integrals. The `fitted`
one uses the representative parameters inside the very same spin and
occupation space, where a null direction has zero matrix. The two SOC
operators, if present, are the [reference and fitted many-electron
matrices](M4_AILFT_THREE_SOC.md) in that CSF basis. Fitting orbital
spin-orbit constants separately may produce a different model.

The coordinate origin is the center of nuclear charge by default.
`origin="mass"` uses the center of mass, and three real numbers give
a point in bohr. The example fixes the origin on Ni. Molecular `dipoles`
and `quadrupoles` include the nuclear and inactive-electron constants
on the diagonal. Set `quadrupole=False` for E1 alone. Repeat
`backend="gpu"` in the fit and in `molecular` to use the GPU paths.
Array results return to the host.

## Explicit orbital operators and radial factors

```python
v = np.diag([0.] + [.4]*3 + [1.2]*5)
r, rr = xas.radial_moments({"sp": .8, "pd": -1.2},
                           {"ss": .9, "pp": 1.1, "dd": 3., "sd": .4})
ion = xas.model(v, {}, {"2p": .61, "3d": .23}, 17, r, quadrupole=rr)
print(xas.group_lines(ion)["f_length"])
```

These are illustrative radial integrals and energies. All inputs to
`model` and `absorption` use atomic units, even when the original ligand
field was tabulated in eV. Convert energies, Slater integrals and SOC
constants to hartree before calculating oscillator strengths.
`model` takes $V$, Slater parameters and a mapping of SOC constants
(or `None` for spin-free), followed by electron count and the raw
coordinate integral. `absorption(h1, h2, nelec, r, quadrupole=rr, z=z)`
accepts general real integrals in the same orbital order and the real
antisymmetric $z$ of $H_\mathrm{SO}=i\,\mathbf z\cdot\mathbf s$. Use
`spins`, `labels`, `limits` and `core_holes` as in `ailft_three`. Pass a
single coupled occupation block. Separate blocks with independent
energy conventions cannot supply coherent cross-block intensities.

The input arrays represent $+r_a$ and $+r_a r_b$ in the orbital basis.
Their shapes are `(3,9,9)` and `(3,3,9,9)`. Supply the full symmetric
second moment including its trace. The electronic minus sign is applied
once in the many-body projection. These two APIs include only the active
electronic moments. Their `origin` records the point already used to
generate the integrals, which defaults to the coordinate zero.
Changing this metadata alone does not translate the operators.

For spherical orbitals $R_l(r)Y_{lm}(\mathbf n)$ at a common origin
`radial_moments` multiplies

$$
 I^{(k)}_{ll'}=\int_0^\infty R_l R_{l'} r^{k+2}\,dr
$$

by $\int Y_{lm}Y_{l'm'} n_a\,d\Omega$ for E1 or by
$\int Y_{lm}Y_{l'm'} n_a n_b\,d\Omega$ for E2. The real harmonics and
exact product quadrature are shared with the Slater angular tensors.
The allowed pairs are sp and pd at $k=1$, and ss, pp, dd and sd at
$k=2$. The ss term contributes only to the trace at the center. Each
radial integral must be given with a sign consistent with the orbital
phases. The Slater fit alone supplies neither these radial scales nor
the dipole borrowing due to ligand admixture. Molecular projection
retains that admixture.

## Projection, thermal weights and lines

Within the ordered basis $(S,i,M)$ a spin-scalar spatial operator $t$
has matrix

$$
 T_{SiM,S'jM'}=\delta_{SS'}\delta_{MM'}
  \sum_{pq} t_{pq}\langle SiS|\sum_\sigma a^\dagger_{p\sigma}
    a_{q\sigma}|SjS\rangle .
$$

The implementation constructs each spin block at highest weight and
repeats it over $M$. It adds the Hermitian SOC matrix to the spin-free
Hamiltonian before diagonalization. For eigenvectors $U$ it contracts
$U^\dagger T U$ with the full complex phases. The same operation on
three number operators gives `occupations` in `shells` order. It
provides the mean shell character of mixed levels without assigning an
edge to a fractional hole by a hard cutoff.

`energies` stores the active eigenvalues in hartree, excluding any common
inactive energy. `states` labels the rows of `vectors`, whose columns are
the ordered eigenvectors. `root_residual` and `metric_error` check the
eigenvalue equations and orthonormality. `initial` as an **input** counts
the low states including magnetic components. All lines go from this
window to higher states outside it. In the example, the 45 low states
span the nominal $3d^8$ manifold and absorb into 80 higher states. The
boundary is a count supplied by the caller. When comparing two models,
check the occupations and gaps on both sides of the boundary.

The default at 0 K equally populates the full lowest level within
$10^{-10}$ hartree. A nonzero temperature (kelvin) requires an explicit
`initial`. Weights are Boltzmann factors normalized in the window.
A boundary gap below $10^{-10}$ hartree or an empty final set raises an
error. The line arrays `initial` and `final` list pairs of zero-based
state indices, with positive gaps `energy` (hartree) and `energy_ev`.
`dipole` and `quadrupole_length` have the lower state as bra and the
line index first. Full `dipoles` and `quadrupoles` have the two state
indices last.

For gap $\omega$, lower-state population $p$, dipole $D$ and raw second
moment $Q$ the isotropic strengths are

$$
 f_\mathrm{E1}=\frac{2p\omega}{3}\|D\|^2,\qquad
 f_\mathrm{E2}=\frac{p\alpha^2\omega^3}{20}
       \left(\|Q\|_F^2-|\mathrm{Tr}\,Q|^2/3\right).
$$

`f_length` gives E1, `f_quadrupole_length` gives E2, and
`f_electric_length` is their sum when E2 is requested. For a fixed
propagation axis $\mathbf n$ and a transverse polarization $\epsilon$,
`polarized` uses $2p\omega|\epsilon^\dagger (D-i\alpha\omega Q\mathbf
n/2)|^2$. This sum includes the signed `f_interference_length`.
Omit the polarization to average the two transverse modes. The
isotropic average cancels the interference. These conventions and
the Gaussian density per eV in `spectrum` use the [CAS/RAS electric
operators](M4_CAS_XRAY_E2.md).

`group_lines` merges adjacent energies within `tol_ev` on each side of
the population boundary separately. It sums each weighted strength,
reports mean gaps and averages the initial and final occupancies over
the two subspaces. Only such a complete sum has an invariant meaning
under arbitrary mixing of degenerate roots at equal weight. A numerical
grouping of distinct states does not change the original weights.

## Scope and sources

- [Rao et al.](https://doi.org/10.1021/acs.inorgchem.4c03893), pp.
  24674–24675, Eqs. (1)–(5), give the ligand-field Hamiltonian and
  fit framework. Retaining three complete shells and using common
  orbital electric moments for both Hamiltonians are choices here.
- [Elnaggar, 2020](https://doi.org/10.33540/1025), pp. 45–47, Eqs.
  (2.20)–(2.23), discusses the multipole expansion and the $2p\to3d$
  dipole and $1s\to3d$ quadrupole channels.
- [Bernadotte, Atkins and Jacob](https://doi.org/10.1063/1.4766359),
  [author manuscript](https://arxiv.org/pdf/1209.2225#page=24),
  Eqs. (85)–(89), gives the angular averages and explains the origin
  dependence of a partial multipole expansion. The [ORCA 7 CASSCF
  manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
  sections 3.15.18–19 describe the RAS spectroscopy controls.
  The [ROCIS chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
  section 5.8.4 cautions about quadrupoles between SOC states.

For a shifted origin by $\mathbf s$, off-diagonal moments obey
$D'=D$ and $Q'=Q-\mathbf s D^\mathsf T-D\mathbf s^\mathsf T$.
For dipole-forbidden lines the E2 result is invariant. For allowed
lines E2 and its interference can depend on the origin. Even with
converged diagonalization, this fixed-origin electric model omits
magnetic, electric-octupole and other contributions needed at the
same order for a complete origin-invariant strength. It does not
include the full plane wave, velocity gauge, dynamical correlation,
empirical edge shifts, core relaxation between states or scattering.

Dense all-$M$ matrices restrict the useful space. The implementation
checks `dense_limit` (default 2000 determinants at a fixed spin
projection) and `max_memory` (default 2000 MB for estimated dense
arrays). The latter omits AO work, allocator overhead and storage
of the supplied fit. The diagonalization and complex transformations
use NumPy or CuPy. AO integrals and determinant and CSF construction
stay on the host.


## Independent checks

The [tests](../tests/test_ailft_intensities.py) compare the complete
angular tensors with libcint integrals over one normalized primitive
Gaussian of each angular momentum. For one s electron the total
isotropic s to p and s to d strengths reduce to
$2\omega I_{sp}^2/3$ and $\alpha^2\omega^3 I_{sd}^2/30$. The p to d
dipole sum per p orbital has squared angular factor $2/3$. In the
one-hole SOC example the $3d_{5/2}$ ground hole can absorb into
$2p_{3/2}$, whereas $2p_{1/2}$ is dark.

A separate two-hole test forms a direct product of 18 spinors with
itself. For the closed spatial shell let $J^\ast_{pq}=\sum_k
[2(pq|kk)-(pk|kq)]$. The zero-hole energy is $2\mathrm{Tr}\,h+
\mathrm{Tr}\,J^\ast$. Each hole sees the **negative transpose** of
the spinor Fock matrix, including SOC. The two holes interact by the
bare Coulomb tensor. Projecting onto antisymmetric products with at
most one s or p hole gives 125 states. This calculation uses Pauli
matrices and a direct antisymmetric product, without CSFs, spin
ladders or the operator projection under test. It checks energies,
the absolute complex moments, occupations through the particle
number and the signed E1/E2 interference for circular incident light.

Further checks cover independent complex rotations in a degenerate
space, orbital sign changes and rotations within shells, a simultaneous
rotation of Cartesian axes and beam, the transverse angular average,
translation of the full charged-ion moments, finite and zero
temperature and both limits on space size. In a nonspherical orbital
test, transforming each set of moments back out of its eigenbasis
gives the same operator, while the two spectra differ.

### Fixed-orbital ORCA 7.0.0 controls

The [benchmark](../benchmarks/ailft_intensities.py) uses the fixed
[Ni²⁺ def2-SVP orbitals](../benchmarks/data/ailft_orbital_orca7.json)
from the `ras` run. This is a comparison of final CI matrices and
electric properties at the same orbitals. The [CAHF iteration
issue](M4_AILFT_CAHF.md) is separate. The direct `orca_lft -sim` runs
reported in [the spin-free study](M4_AILFT_THREE.md) stopped during
the dipole step after printing CI energies. Those outputs supply no
intensity reference. Here the native comparisons are **RAS-CI** runs
in the main ORCA driver. They check the fitted result as well for
this spherical ion, where the fit reproduces the Hamiltonian. The
NiF₂ comparison below assesses the approximation when the fit is
inexact.

Both native CI runs used `NoIter Moread` and `MaxIter 1`,
`ActOrbs unchanged`, `refs RAS(16:4 1 / 5 / 0 0) end`, 30 triplets
and 35 singlets. For 1s2p3d the rotations exchange MO 0 with 5 and
MOs 2–4 with 6–8. The extractor verifies the subspaces against the
archived orbitals and checks the input echo, version, normal
termination, Boltzmann temperature, allowed channels and complete
list of terminal roots. Both use `SOCType 3`, `SOCFlags 1,4,3,0` and
`SOCMaxCenter 4`. In Electrolites the exact SOMF density uses the
equal average over spins after averaging the roots within each. The
s,p,d occupations are 1.845238095, 5.535714286 and 8.619047619.
The origin is Ni.

With `DoSOC true` the lowest J=4 level has nine components. In both
examples the default printed starting states were only indices
0–2. Varying `NInitStates` inside `%casscf rel` gave the following
length-form tables. Values count lines from these states to **all
80** higher s or p hole levels. The other printed transitions within
the 45 low states are outside our chosen window.

| Input | Initial states | Lines per shell set |
|---|---:|---:|
| omitted | 3 | 240 |
| `NInitStates 9` | 9 | 720 |
| `NInitStates 21` | 21 | 1,680 |
| `NInitStates 45` | 45 | 3,600 |

The [OPI 3.0 QdptRel description](https://www.faccts.de/docs/opi/3.0/docs/contents/api/opi/input/blocks/block_mrci/index.html)
mentions MCD for `NInitStates`. Its effect here on absorption output
was measured with this executable. Attempts with `ProjectedStates`
instead, at 9, 21 and 45, gave `Unknown identifier in CASSCF::REL
block`. The explicit 45-state run retains all thermally populated
components at 300 K. In the spin-free table ORCA lists one triplet
component. Isotropic strengths summed over a complete final
multiplet are independent of the starting component in a spherical
term. The within-term spread in our population-weighted strengths was
below $5\times10^{-13}$ for both scalar and SOC tests.

The [stored table](../benchmarks/data/ailft_intensities_orca7.json)
compresses 7,200 SOC and 40 spin-free core transitions to one row per
initial component and complete final multiplet. The fields give the
initial index, first and last final indices, mean gap in eV and
summed strength. The parser reads the fixed-origin length table,
checks that the unwanted channels print zero and uses the more
precise `fosc(D2+M2+Q2)` column. In this ion only D2 contributes at
the p edge and Q2 at the s edge to the printed resolution. The SOC
total already includes the population, unlike the separate D2, M2,
Q2 columns. Isolated entries within a degenerate final level can
change under rotation. Compare the sum per initial component using
`compare`. The spin-free sum uses unit weight for the chosen
component.

| Orbitals | SOC | Max gap error (eV) | Max E1 error | Max E2 error |
|---|:---:|---:|---:|---:|
| 3s3p3d | off | 4.76e−7 | 1.27e−11 | 2.35e−13 |
| 3s3p3d | on | 4.98e−7 | 7.05e−10 | 4.99e−14 |
| 1s2p3d | off | 2.27e−7 | 2.33e−11 | 2.85e−14 |
| 1s2p3d | on | 5.70e−7 | 1.71e−10 | 2.13e−14 |

The table bounds the observed differences for both Hamiltonians.
For example, the 3p dipole groups at 66.205636 and 72.083993 eV
give 0.27625960465 and 0.60157704522 in the spin-free native run.
At 1s the quadrupole sum is $4.56833275\times10^{-6}$. For the gap
comparison only, use ORCA's [independently measured
27.2113834 eV/Eh](M4_AILFT_THREE.md). The package conversion
27.21138602 eV/Eh yields 8285.675041 eV for the spin-free 1s line
versus 8285.674243 eV in the native table. The conversion explains
the 0.000798 eV offset. The oscillator strengths use hartree
throughout.


### NiF₂ and device comparison

The real-molecule control uses the [bent NiF₂ geometry and frozen
core protocol](M4_AILFT_ORBITAL.md), Ni/def2-SVP and F/6-31G. The
protected valence state average converged after 29 accepted steps
to a gradient norm of $7.15\times10^{-7}$. The spin-free fit
determines 52 of 62 directions and the SOC fit determines both
constants. The benchmark checks the occupations for the nominal
$d^8$, $2p^5d^9$ and $1s^1d^9$ groups of sizes 45, 60 and 20. Here
are the sums over the indicated band and the corresponding
strength-weighted centroids at 300 K, with origin at Ni. The second
band reports E2 separately even when the molecular dipole is allowed.

| Hamiltonian | SOC | 2p E1 | Centroid (eV) | 1s E2 | Centroid (eV) |
|---|:---:|---:|---:|---:|---:|
| RAS | off | 0.260619 | 868.230 | 7.32724e−6 | 8287.211 |
| Fitted | off | 0.259978 | 868.398 | 7.59659e−6 | 8287.388 |
| RAS | on | 0.259990 | 864.916 | 7.17937e−6 | 8287.273 |
| Fitted | on | 0.259564 | 865.649 | 7.43462e−6 | 8287.416 |

With SOC the fitted 2p E1 centroid rises by 0.733 eV and the 1s E2
sum grows by about 3.56%. These changes include shifts in the low
levels that set the thermal weights. Neither orbital moments nor
the energy origin were refitted. This is a Hamiltonian-model
comparison, without experimental calibration.

The benchmark also solves the coupled one-hole RAS with
[`cas_xray`](M4_CAS_XRAY.md) in the same orbitals. That implementation
first diagonalizes by spin, then builds transition densities from
particle-removal amplitudes. Both reuse the electric-strength
formulas. In the CPU and A100-SXM4-40GB runs, over the two atomic
spaces and the molecular example, the grouped reference and H15
tables differed by less than $6\times10^{-11}$ eV for gaps,
$2\times10^{-11}$ for E1 and $2\times10^{-15}$ for E2.
The atomic results agree to the reported digits on both devices.
For NiF₂, including independent orbital optimizations on each
backend, the two centroid differences between CPU and GPU were
below $2\times10^{-6}$ eV and the absolute band-strength differences
were below $7\times10^{-9}$ for E1 and $5\times10^{-13}$ for E2.
These differences can vary with orbital convergence.

## Reproduction

Run the following from the repository root. The second benchmark and
the device tests require CuPy and a supported GPU.

```bash
python -m pytest -q tests/test_ailft_intensities.py tests/test_ailft_intensities_gpu.py
python -m benchmarks.ailft_intensities --molecule
python -m benchmarks.ailft_intensities --molecule --gpu
```

To regenerate the native controls, set `ORCA_PATH` to the directory
containing ORCA 7.0.0 and `work` to a new scratch directory. The
extractor writes a new archive in that directory.

```bash
python -m benchmarks.ailft_intensities --decks "$work"
for k in ras inner outer
do
    if [ "$k" != ras ]
    then
        cp "$work/ras/calc.gbw" "$work/$k/seed.gbw"
    fi
    (cd "$work/$k" && "$ORCA_PATH/orca" calc.inp > calc.out &&
        "$ORCA_PATH/orca_2mkl" calc -molden > convert.log)
done
python -m benchmarks.ailft_intensities --collect "$work" --data "$work/native.json"
python -m benchmarks.ailft_intensities --data "$work/native.json"
```

For the window controls, in separate directories reuse `seed.gbw`
and edit only the `NInitStates 45` line of the two CI inputs as
specified above. The archive extractor requires the complete
45-state version.

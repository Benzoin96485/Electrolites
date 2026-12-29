# A12 · ZNDDO/1 and ZNDDO/2

`electrolites.znddo.ZNDDO` implements molecular RHF and UHF energies,
Cartesian SCF gradients, real orbital stability, valence CIS and canonical
valence MP2. The calculation runs locally without ORCA. Total energies use
hartree and gradients use hartree/bohr. The energy excludes a heat-of-formation
reference shift.

```python
from pyscf import gto
from electrolites.znddo import ZNDDO

mol = gto.M(atom='O 0 0 0; H 0 0 .97', spin=1, basis='sto-3g', verbose=0)
mf = ZNDDO(mol, 'ZNDDO/1').run()
print(mf.e_tot, mf.gradient(), mf.spin_square())
print(mf.scf_summary['gaps'], mf.stability().curvature)
cis = mf.cis(4)
print(cis.energies, cis.spin_square, cis.oscillator_strengths)
print(mf.mp2().e_corr)
```

## Scope and conventions

- The PySCF molecule supplies coordinates, elements, charge and spin.
  The SCF uses its own orthogonal valence basis. ECPs, ghosts and periodic
  systems are outside scope. An open shell selects UHF by default.
- Validated elements are H, Li–F, Na–Cl, Sc–Zn and Br. Each metal from Sc
  through Zn has a full real d shell. Sc–Cu use two Slater exponents for d,
  Zn uses one, and Br has different s and p exponents. The implementation
  rejects elements added to other NDO families until ZNDDO has been checked
  independently. `ZNDDO_1` and `ZNDDO_2` are accepted aliases.
- `parameters={'Fe': {'betad': 26.}}` overrides a positive resonance
  magnitude in eV. The diagonal core and Slater–Condon parameters also use
  eV. `pp_sigma` and `pp_pi` scale the corresponding p–p overlap channels.
  Both default to 1. The tables in [`_ndo_parameters.py`](../electrolites/_ndo_parameters.py)
  retain the printed precision of ORCA 7.0.0.
- `backend='gpu'` runs SCF, the MO transformation, CIS matrix solution and
  MP2 contractions with CuPy. Integral generation, gradient assembly and
  spin diagnostics use the CPU. The in-core pair tensor requires
  $8N_{\rm atoms}^2w^4$ bytes for the ERIs, with $w=1,4,9$ according to
  the largest atom. Construction uses a host copy. CIS diagonalizes the
  full selected singles matrix even if only a few roots are returned.
- `mf.cis()` uses spin-adapted RHF or spin-conserving UHF singles.
  `singlet=False` selects RHF triplets. `dipole='gaussian'` uses the
  shared three-Gaussian transition-dipole approximation. `frozen` and
  `nvir` select the per-spin windows in CIS and MP2. Analytic gradients
  are available for SCF, [CIS](M6_NDO_CIS_GRAD.md) and
  [MP2](M6_NDO_MP2_GRAD.md). Inspect spin, stability and orbital gaps before
  interpreting an excitation spectrum or a perturbative correction.
  MP2 rejects inverted and vanishing occupied–virtual gaps.
- This model shares valence parameters with ZINDO/1 and /2. The
  [ORCA 7 manual, §3.5](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
  describes the extension to NDDO electrostatics. For the underlying INDO
  parameter context see [Ridley and Zerner (1973)](https://doi.org/10.1007/BF00528484)
  and [Bacon and Zerner (1979)](https://doi.org/10.1007/BF00547605).
  These are model references. The two-centre evaluation below follows
  directly from Coulomb's law.

## Hamiltonian and analytic derivatives

For orbitals $i,j$ on A and $k,l$ on B, retain $(ij|kl)$ and its
permutations. Products of orbitals on distinct atoms vanish in the
electron-repulsion tensor. On-site monopoles come from spherical Slater
charge integrals and the remaining one-centre coefficients use the shared
Slater–Condon expansion. With $q_k$ the neutral population of the shell
divided by its degeneracy, the diagonal atomic blocks are

$$
H_{ij}=U_i\delta_{ij}-\sum_{B\ne A}\sum_{k\in B} q_k(ij|kk).
$$

The off-diagonal blocks are $H_{ik}=-(\beta_i+\beta_k)S_{ik}/2$ with
the Slater overlaps and their derivatives from the shared NDO code.
Nuclear repulsion uses the valence core charges $Z_AZ_B/R_{AB}$.
For real spin densities $P^\sigma$ and $P=\sum_\sigma P^\sigma$,

$$
E=\operatorname{Tr}(PH)+\frac12\sum_{ijkl}
\left(P_{ij}P_{kl}-\sum_\sigma P^\sigma_{ik}P^\sigma_{jl}\right)
(ij|kl)+E_{\rm nuc}.
$$

The SCF metric is the identity. At a stationary determinant the gradient
therefore uses the explicit coordinate derivatives of $H$, the retained
ERIs and nuclear repulsion, contracted with the fixed densities. Rotation
of the Slater products and of the resonance overlaps contributes to those
derivatives.

### Two-centre integral evaluation

[`znddo_integrals.py`](../electrolites/znddo_integrals.py) expands the
real angular products in harmonics of mean square one through rank 4.
Five Legendre nodes and twelve azimuthal angles integrate the angular
projection exactly through degree eight. In the bond frame only matching
azimuthal harmonics couple.

For each term $c r^p e^{-ar}$ in $r^2 R_i R_j$, where $p=n_i+n_j$, the
rank-$L$ part of the potential is

$$
V_L(r)=\frac{c}{2L+1}
\left[
\frac{\gamma(p+L+1,ar)}{a^{p+L+1}r^{L+1}}+
\frac{r^L\Gamma(p-L,ar)}{a^{p-L}}
\right].
$$

Here $\gamma$ and $\Gamma$ are the lower and upper incomplete gamma
functions. Integrate the charge product on A against this potential on B
in $x=(r_A+r_B-R)/2$, $y=(r_A-r_B+R)/2$. After azimuthal averaging the
volume factor is $r_A r_B/R$. Scaled Gauss–Laguerre quadrature in $x$
uses 32 points for s,p and 48 when d is present. Gauss–Legendre in $y$
uses at least the same order and grows with separation and exponents.
The far tail beyond 70 exponential decay lengths is omitted.

Translation and integration by parts move the radial derivative onto
the density on A as $\partial_z\rho_A$ with the axis pointing towards B.
For each displacement component the angular derivative follows from
the infinitesimal rotation
$\Omega=(e_i u^T-u e_i^T)/R$ of the unit bond vector $u$.
The d representation acts on symmetric traceless tensors as
$\delta Q=\Omega Q-Q\Omega$. This avoids a polar-axis singularity.

## Reference set and reproducibility

[`benchmarks/data/znddo.json`](../benchmarks/data/znddo.json) contains
59 geometries and 260 ORCA 7.0.0 inputs represented by their exact deck
components. There are 150 ordinary or control SCF jobs, 72 displaced
single points and 38 CIS jobs. The archive keeps the lower triangle of
the printed one-electron matrix and the occupied MO columns as integers
in units of $10^{-6}$ in ORCA AO order. It also keeps the first four
raw CIS `STATE` lines, selected orbital tables and convergence criteria.
The reference geometry conversion is 0.5291772083 Å/bohr. Energies use
the printed `Total Energy` line, checked against the engrad file when
present. The energies and gradients are never used to fit parameters.

```bash
python -m pytest -q tests/test_znddo.py
python -m benchmarks.znddo --free --scan
python -m benchmarks.znddo --backend gpu
```

The first command checks the closed-form H₂ solution, pair reciprocity,
the independent spherical monopole integral, 80-point quadrature,
Cartesian finite differences, dense AO and spin-orbital contractions,
determinant spin raising, stability and external controls. The replay
runs without a vendor executable. `--free` adds a neutral-atom start,
`--scan` evaluates all fixed-density Cartesian components at three step
sizes, and `--verbose` prints each case. To regenerate on a compute node
with a local ORCA 7.0.0 installation, use a fresh scratch directory.

```bash
work=$(mktemp -d "$SCRATCH/znddo.XXXXXXXX")
python -m benchmarks.znddo --inputs "$work"
for dir in "$work"/z_znddo*; do
    (cd "$dir" && "$ORCA_PATH/orca" calc.inp > calc.out 2>&1) || echo "$dir failed"
done
python -m benchmarks.znddo --extract "$work" --output "$work/new.json"
python -m benchmarks.znddo --archive "$work/new.json" --free --scan
```

The extractor checks the input deck, version, completion and printed
matrix sizes. It records unsupported elements and explicit SCF
nonconvergence separately. The original inputs round-trip byte for byte.
State selection can differ across machines.

On Perlmutter the CPU run passed 120 tests with four CUDA checks skipped.
The A100 run passed all 124. Both backends replayed the complete archive.
The gradient step scan and the neutral-atom start statistics below use
the CPU replay.

## Validation and discrepancies

### Energies and orbitals

ORCA rejected both SbH₃ inputs and failed to converge 12 SCF jobs.
For each of the other 136 jobs the replay orthonormalizes printed
occupied columns, follows the occupied subspace by maximum overlap and
re-solves SCF. This tests that determinant, including excited or unstable
solutions. The largest errors for this set are as follows.

| Quantity | Jobs | Maximum absolute difference | Example |
|---|---:|---:|---|
| One-electron matrix, Eh | 136 | $5.23\times10^{-7}$ | bent ZnH₂ /1 |
| Total energy, Eh | 119 | $7.02\times10^{-6}$ | Zn₂ /1 |
| Total energy at equal printed parameters, Eh | 16 | $9.83\times10^{-9}$ | TiCl₄ /1 |
| Total energy of loose SCF case, Eh | 1 | $5.31\times10^{-5}$ | bent ZnH₂ /1 |
| Analytic gradient versus EnGrad, Eh/bohr | 119 | $1.98\times10^{-4}$ | CoCl₂ /2 |
| Same comparison at equal parameters | 16 | $1.56\times10^{-4}$ | CO /1 |
| Same comparison for loose SCF case | 1 | $1.33\times10^{-3}$ | bent ZnH₂ /1 |

The controls repeat CO, CuCl, FeCl₂, OH, ScF₃, TiCl₄, water and ZnCl₂
under both variants with explicit `%ndoparas` diagonal energies at six
decimals and multipole parameters at four decimals in eV. Their smaller
energy differences support a substantial contribution from parameter
rounding. They do not resolve all residual differences.

An independent CPU run with neutral-atom starting populations left
four of 136 jobs unconverged, the two atomic Zn cases and both linear
ZnH₂ /1 inputs. Of the 132 converged jobs, 26 differed by more than
10 µEh from ORCA. All 26 involved metals. Alternate SCF roots can change
the energy much more than parameter rounding. Use `mf.stability()` and
inspect `mf.scf_summary['gaps']` before choosing a branch. An explicit
`mf.kernel(dm0, mom=True)` can preserve an inverted occupation.

### Inverted occupations and insufficient SCF convergence

The archived ORCA orbital spectra for atomic Ti have negative gaps in
both spin blocks. The recomputed values are −0.229860, −0.245321 Eh for
/1 and −0.116908, −0.132369 Eh for /2. Atomic Zn has −0.277783 Eh for
both variants. The raw occupied and virtual levels agree with the
corresponding projected Fock gaps within $2\times10^{-6}$ Eh. A
vanishing commutator alone is insufficient to establish ground-state
occupation.

For linear ZnH₂ at 1.51 Å, `1_znh2` and `1_znh2_tight` show two
different /1 solutions. ORCA's `VeryTightSCF` branch at
−62.401182032550 Eh has an inverted gap of −0.009299 Eh and a native
internal Hessian eigenvalue of −1.336953 Eh/rad². A symmetric orbital
rotation by ±0.002 rad reproduces that curvature within $10^{-5}$
Eh/rad². The stricter `ConvCheckMode 0` input gives −62.758117347309 Eh,
lower by 0.356935315 Eh. The following independent run uses no ORCA MOs.

```python
mol = gto.M(atom='Zn 0 0 0; H 0 0 1.51; H 0 0 -1.51',
            basis='sto-3g', verbose=0)
mf = ZNDDO(mol)
mf.level_shift = .3
mf.kernel()
mf.level_shift = 0.
for _ in range(2):
    mode = mf.stability()
    mf.kernel(mode.perturbed_density(mf, angle=.8))
```

In the archive geometry convention, this gives −62.401186001,
−62.742433321 and −62.758121675 Eh, with lowest real internal curvatures
−1.336953, −0.049016 and approximately zero. Mode following can depend on
the step size. A nonnegative internal curvature gives a local stability
test within the chosen spin restriction.

In the bent `1_znh2b` case the ORCA energy change passed its threshold
while the printed maximum density change was $1.8194\times10^{-5}$
against $10^{-8}$ and the orbital gradient was $5.9689\times10^{-5}$
against $2\times10^{-6}$. The fixed printed density gives a 4.63 µEh
difference. Relaxation moves the difference to 53.04 µEh. The stricter
`1_znh2b_tight` did not converge within 500 cycles. We retain this case
as an unresolved external convergence discrepancy.

### Derivative evidence

For H₂, CO, water, OH, CuCl, MnH, FeCl₂, ScF₃ and TiCl₄ with both
variants, central differences of relaxed native energies on atom 2
along z at $h=10^{-4}$ bohr agree with analytic gradients within
$1.44\times10^{-8}$ Eh/bohr. Tests also check random directions with
a four-point stencil, translations and torques.

A second experiment holds the density fixed and displaces every
coordinate. Maximum deviations from ORCA EnGrad are
$1.161\times10^{-4}$, $1.207\times10^{-6}$ and $4.643\times10^{-4}$
Eh/bohr for steps 0.005, 0.01 and 0.02 bohr. For H₂ the 0.01 step
matches EnGrad to $2\times10^{-13}$ Eh/bohr. This is consistent with
a 0.01-bohr central difference of fixed-density terms in the reference.
The experiment cannot determine its internal algorithm.

The separate ORCA relaxed energy differences show step sensitivity.
For FeCl₂ /1 with `ConvCheckMode 0` the errors relative to the native
analytic derivative are $6.77\times10^{-6}$, $9.42\times10^{-5}$ and
$3.35\times10^{-4}$ Eh/bohr for 0.001, 0.0001 and 0.00001 bohr.
An energy perturbation of order $10^{-8}$ Eh is sufficient to produce
these differences. The source of the perturbation remains uncertain.

### CIS and spin diagnostics

Among 20 spectra at `NRoots 4`, five have a first-four energy discrepancy
above 0.001 Eh. They are FeCl₂ and TiCl₄ under both variants and MnH /1.
Requesting more roots restores the low-energy sequence. For example,
the linear quintet FeCl₂ /1 case at 2.2 Å gives the following values in Eh.

| Calculation | Root 1 | Root 2 | Root 3 | Root 4 |
|---|---:|---:|---:|---:|
| ORCA, 4 roots | 0.004094 | 0.004094 | 0.084575 | 0.084575 |
| ORCA, 16 roots | 0.004094 | 0.004094 | 0.084575 | 0.084575 |
| ORCA, 40 or 122 roots | −0.000008 | 0.004094 | 0.004094 | 0.010448 |
| Native dense CIS | −0.000008 | 0.004094 | 0.004094 | 0.010448 |

The 16, 40 and 122 root jobs use identical solver tolerances and
`MaxDim 30`. This isolates a dependence on the request size. The
smallest approximate roots can omit lower solutions. Using the largest
archived request for each spectrum yields maximum differences of
$2.98\times10^{-6}$ Eh and $5.22\times10^{-5}$ in oscillator strength
over all 20 first-four comparisons. Individual intensities can rotate
within degenerate spaces. Negative eigenvalues are retained as reference
diagnostics with zero absorption strength.

For doublet OH /1 the raw `1_oh_cis` lines report $\langle S^2\rangle$
of −0.665466, −0.511541, 0.732077 and −0.159922. All four violate
the lower bound for $M_S=1/2$. The native values are 0.7512028,
0.7511998, 2.6979031 and 0.8020969. Independently, the tests expand
each CIS root into signed determinant bit masks and apply
$S_+=\sum_{pq}\langle p_\alpha|q_\beta\rangle
a^\dagger_{p\alpha}a_{q\beta}$. The identity
$\langle S^2\rangle=M_S(M_S+1)+\|S_+\Psi\|^2$ agrees to better than
$10^{-13}$ for all roots tested, including frozen windows for OH,
FeCl₂ and MnH. This supports a defect in the reference spin diagnostic
for these cases. The OH excitation energies still agree within
$4\times10^{-7}$ Eh.

CIS is further checked against explicit dense spin-orbital singles
matrices, and MP2 against a sum over distinct occupied and virtual
spin-orbital pairs for water, OH, CuCl and MnH. Additional
[direct ORCA MP2 controls](M6_NDO_MP2_GRAD.md) include ZNDDO/1 and /2.
The reported MP2 gradient differs from the derivative of the corresponding
energy even for H₂.

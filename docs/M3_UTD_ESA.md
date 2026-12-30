# Spin-conserving excited-state absorption from UHF and UKS

Use [`ops.transient`](../electrolites/ops.py) on converged, all-orbital
TDHF or TDDFT roots. `method='quadratic'` gives the double residue of
the adiabatic quadratic density response. A line connects two excited
states in the same $M_S$ sector. The unrestricted orbitals and the
response can be spin contaminated. There is no spin projection,
multiplicity filter or spin degeneracy factor.

The example uses a small doublet to exercise both spin channels.

```python
import numpy as np
from pyscf import dft, gto
from electrolites import ops

mol = gto.M(atom='H 0 0 0; H 0 0 .8; H .8 .1 .21', spin=1,
            basis='sto-3g', unit='Angstrom', verbose=0)
mf = dft.UKS(mol, xc='pbe0')
# For CUDA, uncomment the following line before the SCF calculation.
# mf = mf.to_gpu()
mf.grids.level = 2
mf.small_rho_cutoff = 0.
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=160)
td = mf.TDDFT().set(nstates=3, conv_tol=1e-8, lindep=1e-18, max_cycle=160).run()
r = ops.transient(td, 1, method='quadratic', return_density=True)
print(r['initial'], r['final'], r['energy_ev'], r['f_length'], r['f_velocity'])
print(r['pole_distance'], r['response_residual'])
spin_dm = r['spin_transition_density']   # alpha, beta
grid = np.linspace(0, 15, 1501)
profile = ops.spectrum(r, grid, fwhm_ev=.15)
```

- `initial` is a **one-based** input root or `'all'`. Gaps above
  $10^{-8}$ hartree are sorted in increasing order. `initial` and
  `final` keep the original root numbers. `skipped_pairs` lists
  near-zero gaps. For degenerate states, sum over the entire final
  manifold and average over equally populated initial states. Individual
  lines can change under rotations of either manifold. `ops.spectrum`
  broadens the selected lines without assigning populations or including
  bleach and stimulated emission.
- `spin_transition_density` has shape `(2, lines, nao, nao)` for the
  full X,Y methods with `return_density=True`. `transition_density`
  is its sum over spin. For a spin-independent operator $O$ use
  $\langle I|O|J\rangle=\operatorname{Tr}(O D_{IJ})$. The order
  matters for momentum and magnetic moments. `multipoles=True` adds
  the [OPS](M3_OPS.md) expansion and electric–magnetic rotatory
  strengths. `semiclassical=True` adds plane-wave absorption.
- `method='unrelaxed'` keeps the two diagonal orbital blocks only.
  It skips the driven response and its pole diagnostics. Both full
  methods accept X,Y returned by the pure UKS Casida solver because
  they check the full equations directly. The default `method='cis'`
  remains the [CIS/TDA singles matrix element](M3_UXAS.md). Neither
  approximation is substituted when quadratic response fails.

## Coupled density equations

Start from the idempotent density equation of
[Wang, Yam and Chen, Sec. II B](https://doi.org/10.1063/1.2746034)
with a separate occupied projector $P_\sigma$ for each spin. For the
spin-indexed linear response convention see
[Herbert and Mandal, Eqs. 10.10–10.12](https://www.asc.ohio-state.edu/herbert.44/reprints/SF-TDDFT_book_chapter.pdf#page=11).
We retain only excitations that preserve the electron's spin. With
$e^{-i\omega t}$ time dependence and real occupied-by-virtual
amplitudes, write

$$
R_{n\sigma}=\begin{pmatrix}0&Y_{n\sigma}\\ X_{n\sigma}^T&0\end{pmatrix},
\quad L=R_I^T,\quad R=R_J,\quad \Delta=\omega_J-\omega_I.
$$

`spin_overlap` returns the two terms of
$\sum_\sigma(X_{I\sigma}:X_{J\sigma}-Y_{I\sigma}:Y_{J\sigma})=\delta_{IJ}$.
Only the sum vanishes for distinct roots. Independent normalization
of the spin blocks changes the transition.

For $T_\sigma=L_\sigma R_\sigma+R_\sigma L_\sigma$, the mixed term
of $P_\sigma^2=P_\sigma$ fixes
$H_{\sigma,oo}=-T_{\sigma,oo}$ and $H_{\sigma,vv}=T_{\sigma,vv}$.
Denote these diagonal blocks by $H_d$. Define $G_\sigma(U)=D F_\sigma[U]$
and $K_\sigma(U,V)=D^2 F_\sigma[U,V]$ at the ground state. Both see the
**two** spin perturbations. Taking the mixed coefficient of
$i\dot P_\sigma=[F_\sigma(P_\alpha,P_\beta),P_\sigma]$ gives

$$
\begin{aligned}
Q_\sigma &= [G_\sigma(H_d)+K_\sigma(L,R),P_\sigma]
 + [G_\sigma(L),R_\sigma]+[G_\sigma(R),L_\sigma],\\
\begin{pmatrix}A-\Delta & B\\B & A+\Delta\end{pmatrix}
\binom{\mathrm{vec}(H_{vo})}{\mathrm{vec}(H_{ov}^T)}
&= \binom{-\mathrm{vec}(Q_{vo})}{+\mathrm{vec}(Q_{ov}^T)} .
\end{aligned}
$$

Vector order is $(\sigma,a,i)$. The [implementation](../electrolites/_utd_esa.py)
uses the complete coupled $A,B$ blocks, both signs of every mode,
and $D_{IJ,\sigma}=C_\sigma H_\sigma C_\sigma^T$. Exact exchange
acts on nonsymmetric densities. HF has $K=0$. Adiabatic DFT contracts
the third energy derivative over all spin indices and the density,
gradient and kinetic energy density variables present in the functional.
There is no factor of two on $G$ or one half on $K$. In the closed-shell
limit the spin sum for a same-multiplicity pair agrees with the
[restricted equations](M3_TD_ESA.md).

## Conditions and pole diagnostics

Use a converged real, all-electron molecule in vacuum, a spherical
basis, and conventional integrals. Each spin needs occupied and virtual
orbitals, integer occupations and a positive orbital gap. Frozen
orbitals, symmetry masks, core windows, density fitting, spin flips,
SOC and complex amplitudes are outside this model. Adiabatic LDA, GGA
and kinetic energy density meta-GGA require third derivatives, including
for global and positive-range-separated hybrids. There is no Laplacian
or nonlocal correlation term.

`root_residual` checks both equations for every supplied root
(`root_tol=1e-6` hartree by default). Quadratic response also requires
a stable **complete** spin-conserving spectrum, including states omitted
by the caller. It checks $A-B$ by Cholesky factorization and rejects
nonpositive squared frequencies. `response_residual` checks the signed
solve to $10^{-8}$ hartree. Spin-flip stability requires a separate analysis.

`nearest_pole` and `pole_distance` are in hartree. If any requested
gap lies within `pole_tol` of a pole (default $10^{-4}$ hartree,
minimum $10^{-8}$), the request fails. Accepted distances below
$10^{-3}$ trigger a warning. The thresholds are numerical diagnostics.
Even larger separations can produce spurious intensities because of
[the adiabatic divergence](https://doi.org/10.1021/acs.jpclett.3c00122).
Check the detunings and sensitivity to geometry, basis and functional.

For H₃ in the example, switch to UHF and change the third atom's
$x$ coordinate. At $x=1.01695822$ Å the detuning $\omega_2-2\omega_1$
is $3.05\times10^{-10}$ hartree and the line is rejected. At 1.0168
and 1.0172 Å it changes sign. The warned quadratic length strengths
are 2701 and 1156, while both unrelaxed strengths are about 0.122.
Neither a small residual nor a smooth unrelaxed value validates the
adiabatic result at a pole. [Tests](../tests/test_utd_esa.py) also
omit the resonant intermediate state in NH₂, and omit an unstable
triplet in stretched H₂. Both quadratic requests fail.

## Independent checks

[The benchmark](../benchmarks/utd_esa.py) checks full nonsymmetric
alpha and beta AO matrices on STO-3G H₃ and NH₂. The input roots use
PySCF’s explicit `get_ab` matrices on CPU, independent of both
matrix builders used for ESA.

1. **Time domain.** Four independently rotated determinants evolve for
   100 atomic time units under the nonlinear UHF equation built from AO
   electron repulsion integrals. A signed mixed difference with rotation
   steps 0.001 and 0.0005 is extrapolated to zero step. A fit separates
   both signs of the difference, sum and all homogeneous modes. The
   largest H₃ $1\to3$ error was $8.15\times10^{-11}$.
2. **Two driven fields.** Finite differences of the unrestricted Fock
   commutator build a Jacobian over every MO matrix element of each
   spin, including the diagonal blocks. Two independent Hermitian
   fields drive $-\omega_I+i\eta$ and $+\omega_J+i\eta$. Include
   the mixed second derivative and the two field commutators, remove
   the signed linear residues and extrapolate $\eta$ to zero. For
   NH₂ $1\to2$, the maximum AO error over UHF, LDA/VWN, PBE, PBE0,
   CAM-B3LYP and TPSS was $1.08\times10^{-7}$ on a level-0 DFT grid.
   For H₃ $1\to3$ the first five errors were below $6\times10^{-8}$.
   Reversing the AO orientation gives errors above 0.25.
3. **TPSS boundary.** One real occupied beta orbital in H₃ saturates
   $|\nabla\rho_\beta|^2=8\rho_\beta\tau_\beta$. Unconstrained
   differences leave this domain and give an error of 0.0336.
   [Libxc 7.0.0](https://gitlab.com/libxc/libxc/-/blob/7.0.0/src/work_mgga_inc.c#L54-75)
   can cap the same-spin gradient invariant. A direct `MGGA_X_TPSS`
   probe in the benchmark shows equal exchange energies at and just
   beyond the boundary while the reported gradient derivative is
   nonzero. For the **finite-difference control only**, add a small
   positive occupation to each virtual orbital and extrapolate the
   potential to the boundary from inside. Occupation scales of
   $2\times10^{-5}$, $10^{-5}$ and $5\times10^{-6}$ gave errors of
   $9.97\times10^{-7}$, $7.06\times10^{-7}$ and $4.11\times10^{-7}$.
4. **Static and closed-shell limits.** At $I=J$ the internal equation
   agrees with an independent [orbital Lagrangian](M3_EXCITED_POPULATION.md)
   for the relaxed difference density, spin by spin. On water, 18
   same-multiplicity pairs at HF, PBE and PBE0 agreed with restricted
   transition densities within $5.3\times10^{-14}$. All 27 cross-sector
   spin sums vanished within $7.7\times10^{-13}$. The
   [archived Dalton residues](M3_TD_ESA.md) test this **closed-shell
   limit only**. The two oscillator-strength gauges agreed with Dalton
   within $1.8\times10^{-7}$ in that check.

Additional tests change root phases and order, rotate degenerate
states, translate the origin, reflect an H₂O₂⁺ enantiomer and change
the quadrature and line batches.

## Native ORCA controls

Following the [ORCA 7 manual, Sec. 5.7.16](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html),
the [driver](../benchmarks/utd_esa_orca.py) starts from the matched
[UHF/UKS valence inputs](../benchmarks/data/uxas_orca7.json). It uses
NH₂ (doublet) and CH₂ (triplet), each at UHF, PBE and PBE0 with
def2-SVP, no frozen core, RI or COSX. For each case it repeats the
following controls with and without the optional optical expansion
and plane wave. The [archived results](../benchmarks/data/utd_esa_orca7.json)
include input hashes, root energies, process return codes, message and
table checks.

| ORCA 7.0.0 input | Runs | Normal terminations | Excited-to-excited rows |
|---|---:|---:|---|
| TDA true, DoTrans All | 12 | 12 | present |
| TDA false, DoTrans omitted | 12 | 12 | absent |
| TDA false, DoTrans All | 12 | 0 | absent |
| TDA false, DoTrans true, IRoot 1 | 12 | 0 | absent |

The five full-response root energies for a given molecule and method
were identical to the printed six decimals in all six full-response
variants. Both full `DoTrans` forms reached RPA transition density
generation, printed `SE>SE Transition densities ONLY implemented in RHF`
(`orca_cis/cis_uv.cpp` line 705) and reported error termination in CIS.
**All 48 processes returned exit code zero.** The driver checks the
actual completion messages. These outputs provide comparisons for
linear-response roots. They contain no unrestricted full-response
excited-state intensities to compare. For restricted inputs, see
[the separate native controls](M3_TD_ESA.md).

### Quadrature sensitivity

Triplet CH₂ illustrates why a cross-code comparison needs a grid check.
The table shows maximum absolute deviations in hartree over its five
linear-response roots against the ORCA 7.0.0 values.

| PySCF grid level | PBE | PBE0 |
|---:|---:|---:|
| 3 | 7.53e-5 | 6.38e-5 |
| 4 | 7.37e-7 | 5.67e-7 |
| 5 | 4.68e-7 | 5.64e-7 |
| 6 | 4.43e-7 | 5.64e-7 |

Ten more CH₂ inputs with `DoTrans` off isolate integration accuracy
and functional parameters. Changing both ORCA grids from 99,475 points
to 243,748 (`IntAcc 11`, `IntAccXC 11`, `GridPruning 0`) left every
printed energy unchanged. Switching to Libxc or explicitly setting
PBE's $\mu,\beta$ to the [higher precision constants](../benchmarks/velocity_grids.py)
at either grid moved the second PBE0 root by one unit in the last
printed decimal. These controls do not establish sub-microhartree
agreement. Converge both frequencies and strengths separately.

## Computational cost

Let $n=\sum_\sigma n_{o\sigma}n_{v\sigma}$. Dense diagonalization
uses $O(n^2)$ memory and $O(n^3)$ work. Storage for the selected
lines also scales with their number times the squared basis size.
Use this path for modest orbital spaces.

- `response_builder='in-core'` uses bounded conventional AO integral
  storage and a single quadrature pass for the second and third XC
  derivatives. The Coulomb and exchange pair contractions construct
  the complete matrices. UHF reuses the same AO Coulomb and exchange
  tensors for all nonsymmetric Fock derivatives within a call, with
  Coulomb acting on the total density and exchange on each spin
  separately. With AO pair matrices $J_{pq,rs}=(pq|rs)$ and
  $K_{pq,rs}=(pr|qs)$ the derivative is
  $G_\sigma=J(D_\alpha+D_\beta)-K D_\sigma$ in flattened AO indices.
  Keep both orientations of the exchange density. Tests include
  purely antisymmetric spin densities and a 65-density batch.
  Both matrix actions on every supplied root must agree
  with the AO potential derivatives to $10^{-8}$
  hartree (`matrix_residual`).
- When the extra workspace estimate exceeds 512 MiB, a quarter of
  `mf.max_memory` or a quarter of available GPU memory, the directional
  builder applies the potential derivative to batches of at most 32
  orbital pairs. Both builders retain the full response space.
  `block_size` sets the XC quadrature block size (default 4096).
  Third derivatives are contracted in batches of at most 16 lines.
- The backend follows the SCF orbitals. GPU4PySCF and CuPy perform
  directional actions, pair contractions, XC integration, dense
  diagonalization, signed solves and density transformations on the
  GPU. The in-core route requests conventional AO integrals from
  libcint on the host and transfers the restored tensor. Root labels,
  optical AO integrals, final diagnostics, strength assembly and
  broadening use the host. Returned arrays are NumPy arrays.

### Matched timings

The table gives median seconds per `ops.transient` call on Perlmutter
(one CPU thread or one A100-SXM4-40GB). Each row has 24 AOs, five
converged roots and ten upward transitions with both spin densities
returned. DFT used level 4. Each measurement includes the complete
matrix build, optical moments and transfers, with synchronization
before and after the call on CUDA. The median uses three calls after
one warmup and excludes SCF and the initial root solver.

| System | Method | CPU (s) | A100 (s) |
|---|---|---:|---:|
| NH₂ | UHF | 0.0170 | 0.0258 |
| NH₂ | PBE | 2.312 | 0.564 |
| NH₂ | PBE0 | 2.288 | 1.210 |
| CH₂ | UHF | 0.0151 | 0.0251 |
| CH₂ | PBE | 2.380 | 0.615 |
| CH₂ | PBE0 | 2.339 | 1.207 |

Before reusing the two existing AO integral maps for the UHF Fock
actions, these A100 UHF times were 0.722 and 0.730 s. CPU remained
faster for the two small UHF calculations. The four DFT
calculations were 1.9 to 4.1 times faster on A100. Across all 60 lines
the maximum CPU–GPU differences were $5.1\times10^{-9}$ hartree in
gap, $1.5\times10^{-7}$ in either phase-aligned spin AO density,
$2.3\times10^{-9}$ in length strength and $2.0\times10^{-8}$ in
velocity strength. The maximum deviation of any of the 30 original
roots on either backend from printed ORCA values was $1.37\times10^{-6}$
hartree. For NH₂ PBE0 $1\to5$ the length strength changed from
0.0021153 unrelaxed to 0.0084157 in quadratic response. The latter's
velocity strength was 0.0341575. Agreement between devices leaves the
finite-basis gauge difference intact.

### UHF size dependence

A separate NH₂ control transfers the **same** five converged CPU
roots and orbitals to the GPU, preserving their phases. Clearing the
packed CPU SCF integral cache before the measurement includes a fresh
conventional AO integral build on both sides of every call. Each
entry is the median of five warmed, synchronized calls for all ten
lines. Both devices used the in-core builder.

| Basis | AOs | CPU (s) | A100 (s) |
|---|---:|---:|---:|
| STO-3G | 7 | 0.00280 | 0.0154 |
| 6-31G | 13 | 0.00613 | 0.0216 |
| def2-SVP | 24 | 0.0203 | 0.0263 |
| aug-cc-pVDZ | 41 | 0.1656 | 0.0434 |
| cc-pVTZ | 58 | 0.7182 | 0.0933 |

On these inputs the crossover lies between 24 and 41 AOs. The largest
case was 7.7 times faster on the A100. Across all five sizes the maximum
absolute difference in either spin matrix, pole distance or oscillator
strength was below $9.5\times10^{-12}$. The 6-31G $2\to4$ line is
only 0.000793 hartree from a pole and triggers the expected warning.
Its inclusion here measures runtime only.

## Reproduce the checks

Use one OpenMP and BLAS thread per process. The default benchmark
runs the independent small-system controls. The paired comparison
solves the CPU roots from explicit PySCF response matrices and GPU
roots by native iteration. `--repeat` controls the repetitions after
the first call.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_utd_esa.py tests/test_utd_esa_gpu.py
python -m benchmarks.utd_esa
python -m benchmarks.utd_esa --scan
python -m benchmarks.utd_esa --compare --gpu --level 4 --repeat 3
python -m benchmarks.utd_esa --crossover --repeat 5
for level in 3 4 5 6; do
    python -m benchmarks.utd_esa --compare --level "$level" --repeat 1
done
```

To repeat the native controls, point `ORCA_PATH` at an ORCA 7.0.0
installation and use a fresh scratch directory. The benchmark will
reject incomplete input/output pairs. Use `--data` to keep the new
extract separate from the archived fixture.

```bash
python -m benchmarks.utd_esa_orca --run "$SCRATCH/utd-esa-native"
python -m benchmarks.utd_esa_orca --read "$SCRATCH/utd-esa-native" \
    --data "$SCRATCH/utd-esa-native.json"
```

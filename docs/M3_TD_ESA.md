# Excited-state absorption from full TDHF and TDDFT roots

Use [`ops.transient`](../electrolites/ops.py) with `method='quadratic'`
to obtain the double residue of the ground-state quadratic response
function. The inputs are real, converged, all-orbital RHF or RKS
full X,Y roots of **one multiplicity** on a common reference. A pair of
triplets gives the spin-free transition for one spin projection. There
is no multiplicity factor. The default method `'cis'` continues to use
[CIS/TDA singles](M3_TRANSIENT.md), including spin-conserving UHF/UKS.
For all-orbital full X,Y roots on an unrestricted reference, use
[spin-conserving quadratic response](M3_UTD_ESA.md) through the same API.

```python
import numpy as np
from pyscf import dft, gto
from electrolites import ops

mol = gto.M(atom='O 0 0 0; H .08 1.45 1.14; H 0 -1.54 1.06',
            unit='Bohr', basis='3-21g', verbose=0)
mf = dft.RKS(mol, xc='pbe0')
# To run on CUDA, uncomment the next line before the SCF.
# mf = mf.to_gpu()
mf.grids.level = 4
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
td = mf.TDDFT().set(nstates=3, singlet=True, conv_tol=1e-10, lindep=1e-17).run()
r = ops.transient(td, initial=1, method='quadratic', return_density=True)
print(r['initial'], r['final'], r['energy_ev'], r['f_length'])
print(r['pole_distance'], r['root_residual'], r['response_residual'])
grid = np.linspace(0, 5, 1001)
profile = ops.spectrum(r, grid, fwhm_ev=.12)
```

- `initial` is one-based. `'all'` collects every upward pair once. Lines
  are ordered by gap and keep their original labels. Gaps at or below
  $10^{-8}$ Eh go into `skipped_pairs`. For a degenerate manifold the
  individual lines depend on the choice of basis. Sum over the complete
  manifold for an invariant strength.
- The fields and gauges follow [OPS](M3_OPS.md), including optional
  `multipoles=True` and `semiclassical=True`. The line strengths use
  $f_L=2\Delta|\mathbf d|^2/3$ and $f_V=2|\mathbf v|^2/(3\Delta)$.
  `transition_density`, when requested, has shape `(lines, nao, nao)` and
  is spin-summed. Contract an AO operator with
  `np.einsum('xij,nji->nx', operator, r['transition_density'])`. The
  transpose matters for momentum and magnetic observables.
- `method='unrelaxed'` is an **approximation**. It keeps just the
  occupied–occupied and virtual–virtual blocks below, with X and Y in
  their original response normalization. It omits the driven change
  of orbitals. It does not evaluate the quadratic resolvent and has no
  pole diagnostics. The code never switches methods automatically.
- `ops.spectrum` broadens the selected lines. The caller is responsible
  for initial populations. A pump–probe signal would require additional
  contributions such as stimulated emission and ground-state bleach.

## Equation and conventions

The double-residue construction follows the density-matrix formulation
of [Wang, Yam and Chen, Sec. II B](https://doi.org/10.1063/1.2746034)
and the ESA convention discussed by
[Širůček et al.](https://doi.org/10.1021/acs.jctc.5c00159).
Let $P=\mathrm{diag}(1_o,0_v)$ be the **one-spin** projector in real
orthonormal MOs. Use the time dependence $e^{-i\omega t}$ and
$i\dot P=[F(P),P]$. PySCF stores occupied-by-virtual amplitudes with
$2(\|X\|^2-\|Y\|^2)=1$. For a line from $I$ to $J$, define

$$
R_n=\begin{pmatrix}0&Y_n\\X_n^T&0\end{pmatrix},\quad
L=R_I^T,\quad R=R_J,\quad \Delta=\omega_J-\omega_I>0.
$$

The negative-frequency mode is on the left. The mixed coefficient $H$
of the two first-order amplitudes at $\Delta$ satisfies idempotency.
For $T=LR+RL$, its diagonal blocks are
$H_{oo}=-T_{oo}$ and $H_{vv}=T_{vv}$. Denote these two blocks by $H_d$.
Define $G_s$ as the first derivative of the alpha potential for a charge
perturbation. $G$ uses equal spin perturbations for singlet roots and
opposite perturbations for triplets. $K$ is the mixed derivative of the
alpha potential in the two input directions. The source and its solve are

$$
\begin{aligned}
Q &= [G_s(H_d)+K(L,R),P]+[G(L),R]+[G(R),L],\\
\begin{pmatrix} A-\Delta & B\\ B & A+\Delta\end{pmatrix}
\binom{\mathrm{vec}(H_{vo})}{\mathrm{vec}(H_{ov}^T)}
&= \binom{-\mathrm{vec}(Q_{vo})}{+\mathrm{vec}(Q_{ov}^T)} .
\end{aligned}
$$

The flattening order is $(a,i)$. The cross term of two triplet
perturbations is spin even, so $A,B$ are **singlet** matrices in both
cases. The signed expansion includes poles at both $+\omega_k$ and
$-\omega_k$ from the complete charge space, including states outside
the supplied roots. The spin-summed AO density is $2 C H C^T$.
At equal input states and zero frequency this equation gives the relaxed
excited-minus-ground density. The public interface only emits upward lines.

For HF the mixed derivative vanishes. Adiabatic DFT requires the third
derivative of the XC energy. [The implementation](../electrolites/_td_esa.py)
uses spin-resolved derivatives with the two spin signs above, including
density gradients and kinetic energy density where applicable. The
mixed derivative has no factor of one half. The first derivative uses
nonsymmetric density matrices so exact exchange sees both time directions.
One XC evaluation per grid block serves all selected pairs. `block_size`
defaults to 4096 grid points, with further batches of at most 32 pairs.

## Pole safety

An adiabatic kernel can produce a spurious divergence when a difference
frequency approaches a linear-response pole. See
[Dar, Roy and Maitra](https://doi.org/10.1021/acs.jpclett.3c00122).
The default rejection distance `pole_tol=1e-4` Eh and warning threshold
$10^{-3}$ Eh are numerical diagnostics. Neither is a physical linewidth
or a guarantee of reliability. Inspect `nearest_pole` and `pole_distance`
in hartree alongside the line strengths. The whole request fails if any
selected line is within the rejection distance. The minimum allowed
`pole_tol` is $10^{-8}$ Eh. A small equation residual alone cannot
validate a near-resonant intensity.

The [LiH scan](../benchmarks/td_esa_pole.py) uses PBE0/def2-SVP and
locates $\omega_4=2\omega_1$, the situation in Fig. 3 of Dar et al.
On the level-3 CPU grid we found $R=2.64304860$ Å, with a remaining
detuning of $1.78\times10^{-11}$ Eh. The request is rejected. The scan
deliberately lowers `pole_tol` to $10^{-5}$ Eh so both points at
$R\pm0.001$ Å are printed with warnings. Their axial transition moments
reach about 300 au even though both equation residuals are below
$5\times10^{-12}$ Eh. The unrelaxed moments stay close to 0.079 au.
The code supplies no frequency-dependent kernel to correct this pole.

## Scope and cost

- Requires conventional real all-electron closed-shell references,
  spherical bases, positive orbital gaps, a stable full singlet
  eigensystem, vacuum, and no frozen orbitals. The initial residual
  check uses the actual full equations, including X,Y returned by pure
  KS Casida solvers. `root_tol` defaults to $10^{-6}$ Eh. The subsequent
  signed solve checks absolute residuals below $10^{-8}$ Eh.
- Supported adiabatic kernels include LDA, GGA and kinetic energy
  density meta-GGA with third derivatives, including global and
  positive-range-separated hybrids. Nonlocal correlation and
  Laplacian dependence are excluded. Core windows, spin flips,
  SOC, density fitting and solvent require
  separate response equations.
- With $n=n_o n_v$, the dense intermediate eigensystem requires
  $O(n^2)$ memory and $O(n^3)$ diagonalization. The AO/MO matrices
  also require memory proportional to the number of requested lines
  times the square of the basis dimension. This path targets modest
  orbital spaces.
- The backend follows `td._scf.mo_coeff`. GPU4PySCF and CuPy perform
  response actions, XC contractions, dense diagonalization, signed
  solves and density transformations on the GPU. Root selection,
  diagnostic reporting, optical AO integrals, angular grids, final
  strength assembly and Gaussian broadening use the host. Results
  are NumPy arrays on both backends.

## Numerical checks

### Independent dynamics and static limit

[The tests](../tests/test_td_esa.py) use an asymmetric four-hydrogen
STO-3G system. The checks compare the full nonsymmetric AO matrix of
transition $1\to3$ in each multiplicity, so they test the signs of both
even and odd operators.

- Four spin-resolved Slater determinants start with positive and negative
  orbital rotations. They evolve under the nonlinear time-dependent HF
  commutator built directly from AO electron repulsion integrals. A fit
  separates the difference and sum frequencies and the homogeneous
  singlet oscillations. Extrapolating rotation steps 0.001 and 0.0005
  gave maximum density errors $6.1\times10^{-11}$ for singlets and
  $2.7\times10^{-10}$ for triplets.
- A separate calculation drives two independent Hermitian one-electron
  fields at $-\omega_I+i\eta$ and $\omega_J+i\eta$. Real finite differences
  of UHF/UKS Fock commutators give the Jacobian and mixed second derivative
  in **all** MO blocks. The response includes the commutators of each field
  with the other first-order solution. Multiply by $(i\eta)^2$, divide by
  the signed product of the two linear residues and extrapolate the real
  part at $\eta=0.0002,0.0001$ Eh. With HF, LDA/VWN, PBE, PBE0 and TPSS
  in both spin channels, the largest AO error was $4.29\times10^{-8}$.
  The unrelaxed errors ranged from 0.088 to 0.144 on these same cases.
- The zero-frequency check compares $I=J$ to a separately solved
  [orbital Lagrangian](../electrolites/_td_response.py). It also covers
  CAM-B3LYP and both spin channels. Further checks reverse root phases,
  permute inputs, translate the optical origin and check the spectrum
  integral. The [device tests](../tests/test_td_esa_gpu.py) check that
  response actions, singlet matrices, the XC derivative and both unknown
  blocks of the driven equation remain CuPy arrays. On each backend we
  also compare iterative TDHF, PBE and PBE0 roots with dense solutions
  in both spin channels, including the squared-frequency Casida solver.

### Independent double residues in Dalton

The [archived reference](../benchmarks/data/td_esa_native.json) uses
[Dalton](https://doi.org/10.1002/wcms.1172) at
[revision a8844f5a](https://gitlab.com/dalton/dalton/-/tree/a8844f5abd3baf4a494e9c20a585ba580ebfbc7e)
with [Libxc](https://doi.org/10.1016/j.softx.2017.11.002) 7.0.0.
Twelve `*QUADRATIC` / `.DOUBLE RESIDUE` jobs on the water example use
`.DIPLEN` and `.DIPVEL` separately, three roots each for singlet and
triplet spin symmetry and HF, PBE and PBE0. The SCF threshold is
$10^{-10}$ and the response thresholds are $10^{-8}$.
DFT uses Dalton GC2 SSF with radial tolerance $10^{-11}$.

For all 18 upward lines we compare vectors up to a common sign within
each line and independent external job. The table gives maximum absolute
errors against Dalton at different PySCF grid levels. Energies are root
energies in hartree. Vector errors are the maximum Cartesian components
in au. Strengths are dimensionless, reconstructed from the printed
energies and moments. The two codes use different quadratures.

| Backend and grid | Method | Energy | Dipole | Velocity | $f_L$ | $f_V$ |
|---|---|---:|---:|---:|---:|---:|
| CPU 2 | quadratic | 5.94e-7 | 4.06e-5 | 5.72e-6 | 5.28e-7 | 1.35e-6 |
| CPU 3 | quadratic | 1.67e-7 | 5.24e-6 | 7.01e-7 | 8.06e-8 | 1.79e-7 |
| CPU 4 | quadratic | 7.25e-8 | 9.21e-7 | 1.17e-7 | 1.18e-8 | 1.38e-7 |
| CPU 5 | quadratic | 8.05e-8 | 4.31e-7 | 6.80e-8 | 1.50e-8 | 1.05e-7 |
| A100 4 | quadratic | 7.48e-8 | 9.21e-7 | 1.17e-7 | 1.19e-8 | 1.33e-7 |
| CPU 4 | unrelaxed | 7.25e-8 | 0.266 | 0.0434 | 0.0429 | 0.119 |

**A same-state discrepancy.** The Dalton PBE `.DIPVEL` entry
`dalton.pbe-v.moments.2-2` has a z component of 0.93003337 au.
A real same-state density is symmetric and contracts to zero with the
antisymmetric gradient. Electrolites gives zero within $10^{-12}$ au.
The archived HF and PBE0 diagonal velocity components also vanish at
the printed precision. In a second run with `.IPREXM` set to `6` under
`*QUADRATIC`, Dalton assigned the full 0.93003337 to the `E3` term in
[QREXM](https://gitlab.com/dalton/dalton/-/blob/a8844f5abd3baf4a494e9c20a585ba580ebfbc7e/DALTON/rsp/rspvec.F#L3141).
The two `A2` increments printed as zero. The underlying cause remains
unresolved. The archive retains the raw diagonal values separately.
The ESA comparison uses distinct states throughout.

### What ORCA 7.0.0 reports

[ORCA 7 manual section 5.7.16](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
describes `DoTrans` for CIS/TDA expectation values.
[The native checks](../benchmarks/td_esa_native.py) start with the
water RHF, PBE and PBE0 def2-SVP decks in the
[existing transient archive](../benchmarks/data/transient_orca7.json).
At each theory level we ran TDA with `DoTrans All` plus three cases
with `TDA false`, requesting `DoTrans All`, requesting `DoTrans true`
with `IRoot 1`, or omitting the flag.

All 12 runs terminated normally. The nine full-response runs reported
that the Tamm–Dancoff approximation was deactivated and that RPA
transition densities were generated. For each method, the same five
energies were printed to six decimals in hartree across those three
runs. They had zero `TRANSIENT` headings and zero excited-to-excited
rows. All three TDA controls printed the ten pairs in multiple tables.
Thus ORCA provides a positive CIS/TDA control and no numerical
full-response ESA reference in these runs.

The table gives the dimensionless length-gauge strengths for
$S_1\to S_2$. The final two columns are Electrolites predictions from
full X,Y roots. On the level-4 CPU grid the largest absolute error over
all 30 matching TDA lines is $6.47\times10^{-7}$. The largest mismatch
with the 15 printed full-response excitation energies is
$4.56\times10^{-7}$ Eh.

| Model | ORCA CIS/TDA | Electrolites CIS/TDA | Unrelaxed | Quadratic |
|---|---:|---:|---:|---:|
| RHF | 0.15260486 | 0.15260486 | 0.15146789 | 0.13181909 |
| PBE | 0.18609806 | 0.18609813 | 0.18839265 | 0.14707200 |
| PBE0 | 0.17703315 | 0.17703317 | 0.17902602 | 0.14425825 |

### Diffuse water states from the literature

[The benchmark](../benchmarks/td_esa_water.py) uses the water geometry
S1.30, singlet levels in Tables S14 and S16 and strengths in Tables S33
and S35 of the [supporting information to Širůček et al.](https://doi.org/10.1021/acs.jctc.5c00159.s001).
It checks the $C_{2v}$ labels of the lowest $B_1$ and $A_2$ states and
forms their $B_1\to A_2$ line. The 126-function d-aug-cc-pVTZ basis
adds the second diffuse shells from
[Basis Set Exchange v0](https://www.basissetexchange.org/api/basis/d-aug-cc-pvtz/format/nwchem/?elements=1,8)
to PySCF's aug-cc-pVTZ. At this geometry the singular values of its
orthonormalized overlap with the full BSE basis are within
$1.6\times10^{-11}$ of unity. For B3LYP the PySCF alias `b3lyp5` uses
the VWN parameterization in
[Dalton's B3LYP](https://gitlab.com/dalton/dalton/-/blob/a8844f5abd3baf4a494e9c20a585ba580ebfbc7e/DALTON/dft/fun-gga.c#L481).
Using the Libxc 402 default instead raises the two PySCF level-2
excitation energies by about 0.027 and 0.053 eV.

The entries are $(\Delta_{\mathrm{eV}}, f_L, f_V)$ for this one line.
The published calculation used Dalton 2020. The independent rerun used
the revision above, its native functionals, GC2 SSF with radial
tolerance $10^{-13}$ and angular order 59, and one root in each of
irreps 2 and 4. The A100 uses `small_rho_cutoff=0` to retain diffuse
grid points during the SCF. Each column uses its own converged roots.

| Model | Published | Dalton rerun | Electrolites level 4 | Electrolites on Dalton grid |
|---|---|---|---|---|
| B3LYP | 1.336, .281, .279 | 1.33438, .28175, .27964 | 1.33855, .28703, .28727 | 1.33439, .28175, .27965 |
| CAM-B3LYP | 1.558, .286, .287 | 1.55738, .28567, .28599 | 1.55768, .28551, .28598 | 1.55738, .28567, .28599 |
| BHandHLYP | 1.575, .266, .267 | 1.57297, .26649, .26643 | 1.57420, .26700, .26747 | 1.57297, .26649, .26643 |

The level-4 B3LYP velocity strength exceeds the published value by
0.00827. On the same order-59 quadrature the Electrolites and native Dalton
results differ by at most $6.85\times10^{-6}$ eV in the levels and
$5.54\times10^{-6}$ in the strengths. A second, lower-order Dalton grid
(radial tolerance $10^{-11}$, angular order 35) gave maximum differences
of $6.78\times10^{-6}$ eV in levels and $5.22\times10^{-6}$ in strengths
between the two programs. On that grid the B3LYP unrelaxed strengths
are 0.30160 and 0.31143, compared with 0.28286 and 0.28163 from
quadratic response.

On the fine grid, changing the Dalton functional line to
`LIBXC HYB_GGA_XC_B3LYP5` gives 0.28175493 and 0.27964806, reducing the
remaining difference in each B3LYP strength below $5\times10^{-8}$.
With Dalton's Libxc forms for the three functionals (also
`LIBXC HYB_GGA_XC_CAM_B3LYP` and `LIBXC HYB_GGA_XC_BHANDHLYP`), the
maximum differences on 493,078 common points are $3.1\times10^{-7}$ eV
in the levels and $1.24\times10^{-7}$ in the strengths.

The publication and the independent native Dalton rerun still differ
by up to 0.00203 eV in the gap and 0.00102 in the strengths.
The exact quadrature and response thresholds of the
published calculation were unavailable. These numbers show the
sensitivity to quadrature and functional implementation, without
attributing the entire publication difference to a single setting.

## Performance

Perlmutter shared A100, one device and one CPU BLAS/OpenMP thread,
allocation 64193589. [The timing driver](../benchmarks/td_esa.py)
uses `initial='all'` and returns all transition matrices. Each entry
is a median of three complete `ops.transient` calls after one warmup,
with GPU synchronization before and after timing. This includes root
checks, full intermediate matrix construction and diagonalization,
source construction, the signed solve, dipole and velocity integrals,
contractions and transfer of results. SCF and input TD roots are built
once beforehand and timed separately by the driver. GPU startup and
compilation can dominate an isolated run. The two PBE0 systems use
grid level 1 for timing. The finer grids above are used for accuracy.

| Molecule and model | AOs | Lines | CPU s | A100 s | CPU / A100 |
|---|---:|---:|---:|---:|---:|
| H₄ STO-3G HF | 4 | 6 | 0.00166 | 0.0184 | 0.09 |
| Water def2-SVP HF | 24 | 10 | 0.0388 | 0.104 | 0.37 |
| Water def2-SVP PBE0 | 24 | 10 | 0.534 | 0.318 | 1.68 |
| Peroxide def2-SVP HF | 38 | 28 | 0.517 | 0.313 | 1.65 |
| Peroxide def2-SVP PBE0 | 38 | 28 | 3.397 | 0.929 | 3.66 |

The maximum CPU/GPU absolute difference across these five cases was
$8.92\times10^{-9}$ Eh in gaps, $2.74\times10^{-8}$ in length strengths
and $2.36\times10^{-8}$ in velocity strengths, including independent
SCF and TD roots. The level-3 LiH resonance occurred at 2.64304862 Å
on the A100 and triggered the same rejection.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest tests/test_td_esa.py tests/test_td_esa_gpu.py
python -m benchmarks.td_esa --level 4
python -m benchmarks.td_esa --level 4 --orca
python -m benchmarks.td_esa --gpu --level 4
python -m benchmarks.td_esa_water --gpu --level 4
python -m benchmarks.td_esa --gpu --timing --level 1 --repeat 3
python -m benchmarks.td_esa_pole --level 3
python -m benchmarks.td_esa_pole --level 3 --gpu
```

To regenerate [the fixture](../benchmarks/data/td_esa_native.json),
set `DALTON_PATH` and `ORCA_PATH` to the directories containing the
respective launchers. Use separate software environments if needed.
The Dalton calculation needs an external Libxc build with third
derivatives. The two run steps expect new directories.

```bash
python -m benchmarks.td_esa_native --dalton /scratch/dalton
python -m benchmarks.td_esa_native --orca /scratch/orca
python -m benchmarks.td_esa_native --extract /scratch/dalton /scratch/orca --data /scratch/esa.json
```

The optional diffuse-water comparison requires the
[BSE Dalton-format data](https://www.basissetexchange.org/api/basis/d-aug-cc-pvtz/format/dalton/?elements=1,8)
saved as `daug.dalton`. Generate the six native decks and run Dalton
in each directory. Keep one `DALTON.cQUAD` via `-D` to compare on its
actual grid. This reader is specific to serial little-endian Dalton
with 32-bit integers and the supplied symmetry generators. It reflects
the hydrogen sector across $y=0$ with half weights and checks three
displaced Gaussian integrals. Use the cited revision to regenerate the
grid records and the native Dalton response jobs.

```bash
python -m benchmarks.td_esa_water --write-dalton /scratch/water daug.dalton
for case_dir in /scratch/water/*/; do
  (cd "$case_dir" && "$DALTON_PATH/dalton" -D -t "$PWD/tmp" -noarch -nobackup job mol)
done
python -m benchmarks.td_esa_water --read-dalton /scratch/water
python -m benchmarks.td_esa_water --gpu --dalton-grid \
  /scratch/water/b3lyp-diplen/tmp/*/*/DALTON.cQUAD
```

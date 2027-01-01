# Spin projection and thermal spectra for unrestricted TDA

`soc_response.projected_multiplets` projects a selected set of real
UHF or UKS singles to exact total spin before evaluating spin–orbit
coupling (SOC) and electric dipole (E1) matrices. It includes every
magnetic component and diagonalizes their coupled Hamiltonian.
The [screened calculation](M3_SOC_MULTIPLETS.md) remains available
through `multiplets` and `space.mix` with its original safeguards.

Here **exact** describes the spin projection in the finite common orbital
space. The list of input wavefunctions, the spin-free energy model and
the mean-field SOC operator still limit the physical prediction.

## Methylene example

This is the [ORCA spin-flip example geometry](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#collinear-spin-flip-tda-sf-td-dft)
in Å. The minimal basis makes an independent determinant calculation
practical. Root numbers are specific to the geometry, basis and method.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import soc_response

mol = gto.M(atom="C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174",
            basis="sto-3g", spin=2, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=120)
space = soc_response.multiplet_space(mf)  # use mf.to_gpu() for CUDA
for change, sector in space.sectors.items():
    print(change, sector.energy[:4], sector.s2[:4])

choice = dict(states=2, lower=2, higher=1, method="exact")
out = space.project(**choice)
print(out.input_roots, out.input_s2, out.s2)
print(out.gram, out.transform, out.socc_cm, out.levels_cm)
print(out.lines(temperature=300.)["f_length"].sum())
grid = np.linspace(0., 18., 4097)
curve = out.spectrum(grid, temperature=300., fwhm_ev=.1)

hf = space.project(**choice, energy_model="projected_hf")
total = hf.metadata["scf_energy"] + hf.metadata["reference_shift"] + hf.energies
print(hf.roots, total)
```

For a single calculation `soc_response.projected_multiplets(mf, **choice)`
solves only the requested sectors. For several root selections, energy
models or SOC prescriptions use the stored `space`. The real canonical
reference, orbital ordering and transverse XC requirements are shared
with [the existing TDA solver](M3_SOC_MULTIPLETS.md). The orbitals must
span the same spatial space for both spins. Both must have occupied
and virtual orbitals. The reference has $S_0=M_0>0$ as its target
spin and may have a higher measured $\langle S^2\rangle$.

* `states`, `lower` and `higher` select $k=0,-1,+1$ at fixed
  $M=S_0+k\ge0$. Each selection is an integer or a list of distinct
  **one-based** roots sorted by increasing signed TDA energy in the
  source sector. The output respects the supplied selection order in
  the TDA model. Select entire input groups connected by gaps at most
  `degeneracy_tol` ($10^{-7}$ Eh by default). The reference `(0, 0)`
  enters once. Negative spin-flip energies retain their sign.
* All generators with a given $M$ target **only** $S=M$. A state in
  the $M=S_0-1$ sector can be almost entirely a lowered $S_0$ state.
  Inspect `input_s2`, `gram` and the sector eigenvalues before assigning
  it a physical interpretation. Higher-spin components removed by the
  projector do not become new states in another sector.
* `collinear="mcol"` includes the transverse XC kernel when supported.
  Its `samples` parameter is independent of the spin-projection
  quadrature `points`.

## Orthogonality, state labels and energy zeros

For each spin, let $\Phi$ contain the selected columns and
$\Psi=P^S_{SS}\Phi$. The projected columns generally overlap.
`gram` contains $G=\Psi^\dagger\Psi$ before normalization.
`transform` contains the real coefficient matrix $B$ with
$B^\mathsf{T}GB=I$. Each operator uses the same $B$ on both sides.
The diagnostic `metadata["sectors"][k]` gives all Gram eigenvalues
(`weights`), `retained` and `discarded` counts, the full spin-space
`dimension` and a `complete` flag. A weight is the surviving squared
norm of a *linear combination* of input columns.

**`energy_model="tda"`**, the default, uses symmetric Löwdin
orthogonalization $B=G^{-1/2}$. The spin-free diagonal on this basis
holds the original signed TDA energies relative to the SCF determinant.
This is a model assignment for projected operator studies. It gives
no variational bound and the diagonal is generally different from the
energy expectation of the projected wavefunction. The input
`(change, root)` keys stay attached to the orthogonalized columns.
Spin-conserving excitation energies must be positive. This model
requires all Gram eigenvalues to be at least `weight_tol` (default
0.5). It refuses rank reduction because energies assigned to dropped
combinations would be ambiguous.

**`energy_model="projected_hf"`** solves the actual spin-independent
molecular Hamiltonian on the selected projected span. Use conventional
all-electron UHF in vacuum. UKS and density-fitted references are
excluded from this energy option. Orbitals stay fixed. The input TDA
energies select and label generators only. `projected_h` contains
$\Psi^\dagger(H-E_{\rm SCF})\Psi$, including the nuclear term, in Eh.
The implementation checks that the unprojected reference reproduces
the input SCF total to $10^{-6}$ Eh. With $G=U\lambda U^\mathsf{T}$,
canonical orthogonalization uses columns of $U\lambda^{-1/2}$ above
the cutoff, then diagonalizes the corresponding Hamiltonian. The
default `weight_tol` is $10^{-8}$. A deficiency raises unless
`drop_linear=True`. Every requested sector must retain a direction.

In this second model `roots` indexes the **new eigenstates**, ordered
within each spin by increasing energy. The lowest $k=0$ state has key
`(0, 0)`. All other roots are one-based within their output sector.
`metadata["reference_shift"]` is this lowest $k=0$ spin-free energy
minus the input SCF total. `spin_free` and `energies` are relative to
that state, which need not be lowest across spins. Add the SCF total
and the shift to recover absolute energies. The shift is zero in the
TDA model. In both models `input_roots`, `input_energy` and `input_s2`
refer to the original generators. An input index alone no longer
identifies an output column after diagonalization.

In $n$ spatial orbitals with $a=N/2+S$ and $b=N/2-S$ electrons of
each spin, the number of distinct spin-$S$ multiplets is

$$
d_S=\binom{n}{a}\binom{n}{b}-
     \binom{n}{a+1}\binom{n}{b-1}.
$$

Out-of-range terms vanish. A complete sector has retained rank $d_S$.
Even all singles together typically span only a small fraction of this
space. The diagnostic is per spin. It says nothing about missing
multiplicities, orbital-basis completeness or thermal populations of
excluded levels. Check spectra, gaps and individual matrix elements
as the selected space and orbital basis grow.

## Projection and magnetic components

The input generators are $c_X|0\rangle+
\sum_{ia}X_{ia} a^\dagger_a a_i|0\rangle$ in the common reference
phase. In occupied-then-virtual spin-orbital order the raising
matrix $T_+$ contains $C_\alpha^\mathsf{T}S_{\rm AO}C_\beta$ in its
alpha–beta block. With $x=\cos\beta$, $c=\cos(\beta/2)$ and
$s=\sin(\beta/2)$ the real one-electron rotation is
$F=cI+s(T_+^\mathsf{T}-T_+)$.

Use normalized SU(2) projector matrix units
$P^S_{mn}=(2S+1)\int dR\,D^{S*}_{mn}(R)R$, with unit Haar volume.
For fixed spin projections the two azimuthal angles are analytic.
Within a highest-weight block the remaining integral of the rotated
matrix element uses the weight $(2S+1)c^{2S}/2$ on $[-1,1]$.
See [Jiménez-Hoyos et al., Eq. 20](https://arxiv.org/pdf/1202.3148)
and [Li and Chan, Eqs. 17–25](https://arxiv.org/pdf/1703.04789).
With $S_{\max}=\min(N,2n-N)/2$, the polynomial degree is bounded by
$S_{\max}+S$ for a ket of target spin $S$. The implementation uses

$$
n_{\rm GL}=1+\left\lfloor
    (S_{\max}+\max S)/2\right\rfloor
$$

interior Gauss–Legendre nodes. The highest $S$ is taken over all
selected generators. Fewer `points` raise. Increase the order to check
roundoff or conditioning. No full determinant basis is generated by
the production calculation.

### Rotated overlap and spin-free Hamiltonian

Write $F=\left(\begin{smallmatrix}A&B_0\\C&D\end{smallmatrix}\right)$
in occupied and virtual blocks. Define $Q=A^{-1}$, $L=CQ$,
$R=QB_0$, $V=D-LB_0$ and $T_Y=Q^\mathsf{T}YV^\mathsf{T}$.
Only the **reference** occupied block is inverted. Its symmetric part
is $cI$, positive at every node. With $X:Y=\sum_{ia}X_{ia}Y_{ia}$,
the rotated overlap is

$$
{\cal N}_{XY}=\det(A)
\left[(c_X+X:L^\mathsf{T})(c_Y+Y:R)+X:T_Y\right].
$$

A one-body insertion $\mathcal O(W)$ is the derivative of this
overlap under $F\mapsto(I+tW)F$ at $t=0$. For the Hamiltonian
kernel use the spinor transition densities

$$
\rho=\begin{pmatrix} I&0\\ L&0\end{pmatrix},\qquad
\rho_X=\binom{I}{L}X\begin{pmatrix}-L&I\end{pmatrix},\qquad
\rho_Y=\begin{pmatrix}0&0\\T_Y^\mathsf{T}&0\end{pmatrix}.
$$

The potential $G_{\rm ee}(\rho)$ is Coulomb from the spin trace
on both diagonal spin blocks, minus exchange on each of the four
spin blocks. These densities can be nonsymmetric. With
$W=h+G_{\rm ee}(\rho)$ and
$E_R=E_{\rm nuc}-E_{\rm SCF}+\mathrm{Tr}[(h+
G_{\rm ee}(\rho)/2)\rho]$, the rotated Hamiltonian is

$$
E_R{\cal N}_{XY}+
\mathcal O(W)_{XY}-\mathrm{Tr}(W\rho){\cal N}_{XY}
+\det(A)\,\mathrm{Tr}[G_{\rm ee}(\rho_Y)\rho_X].
$$

This follows from the mixed bra and ket derivatives of determinant
overlap times energy. Compare [Tsuchimochi, Eq. 11 and Appendix A](https://da.lib.kobe-u.ac.jp/da/kernel/90002924/90002924.pdf)
([JCP 143, 144114](https://doi.org/10.1063/1.4933113)). Here the
selected space can contain both spin flips and spin-conserving roots.
The calculation performs projection after the input SCF solution,
with no orbital optimization of the projected state.

### Vector operator and signs

The [SOMF prescription](M3_SOC_RESPONSE.md) uses the **original**
spin-summed SCF density. For each real antisymmetric spatial SOC
matrix $z_k$, define $Z_k$ as its alpha-minus-beta insertion and
$U_k$ as its alpha-creation beta-annihilation insertion. The physical
operator is $i\sum_k z_k\sigma_k/2$ in spinor notation.

The electric dipole and the Hamiltonian commute with spin. One
projector suffices for their same-spin highest-weight matrix elements.
A rank-one operator generally needs projection on both sides.
Between equal highest weights the reduction is

$$
P^S_{SS} Z_k P^S_{SS}
=\frac{S Z_k P^S_{SS}+\sqrt{2S}U_k P^S_{S-1,S}}{S+1}
$$

in the fixed-$M=S$ matrix element, with a zero singlet block.
The second contribution uses
$d^S_{S-1,S}=\sqrt{2S}(s/c)c^{2S}$.
The total integrand therefore uses $S[Z_k+2(s/c)U_k]/(S+1)$
times the same highest-weight projector quadrature. The extra term
removes the higher-spin component on the bra. Compare
[Li and Chan, Eq. 32](https://arxiv.org/pdf/1703.04789#page=23).

Between adjacent spins the stretched raising matrix element satisfies

$$
P^{S+1}_{S+1,S+1} U_k P^S_{SS}=U_k P^S_{SS}.
$$

Indeed $U_k$ takes $M=S$ to $M=S+1$ and a rank-one operator cannot
raise total spin beyond $S+1$. The result already has pure spin.
This fixes a normalization detail when comparing with Eq. 31 of
the [open Li–Chan manuscript, v3](https://arxiv.org/pdf/1703.04789#page=23).
There the printed prefactor is $(2S_h-1)/(2S_h+1)$ with $S_h=S+1$.
For the normalized matrix units here, conversion of the angular
integral in [Eqs. 46–48](https://arxiv.org/pdf/1703.04789#page=36)
introduces $(2S_h+1)/(2S+1)$ and cancels that ratio. A direct
two-electron check gives
$\langle1\alpha\,2\alpha|a^\dagger_{2\alpha}a_{1\beta}
|1\alpha\,1\beta\rangle=+1$ on these pure states. The printed ratio
alone would give $1/3$. This comparison concerns the open manuscript
and the above conventions only.

The [existing spin tensors](M3_SOC_MULTIPLETS.md) expand every
highest-weight matrix in descending $M$. The reverse SOC block is
the Hermitian conjugate. Nonzero spin-free SOC elements require
$|\Delta S|\le1$, $|\Delta M|\le1$ and at least one nonzero spin.
E1 requires $\Delta S=\Delta M=0$ before mixing. The dipole is
electronic $-\mathbf r$ in a.u. relative to the original determinant
expectation. Subtracting the common scalar times the projected
metric leaves all transitions unchanged. A root phase or a real
orthogonal rotation of a degenerate group acts simultaneously on
both operators and every associated magnetic component.

## Thermal lines and spectra

`out.labels` gives `(root, S, M)` for each spin-free basis state.
`spin_free`, `soc` and `energies` use Eh. `vectors` has the eigenvectors
of `diag(spin_free)+soc` as columns. `unmixed_dipoles` and `dipoles`
use Cartesian, bra, ket order. `socc_cm` is the SOC Frobenius norm
over both magnetic indices per root pair, in cm⁻¹. `levels_cm` measures
mixed levels from the lowest mixed eigenvalue.

`lines(temperature=0., tol=1e-10, polarization=None)` works with
the **mixed** levels. The grouping threshold `tol` is in Eh. Adjacent
levels with gaps up to this threshold form one group with energy
$\bar E_i$ equal to their arithmetic mean and size $g_i$. Use a
threshold below any physical splitting to be resolved. This default
is smaller than the TDA root selection tolerance. The inherited
`oscillator_strengths` uses the latter for its ground-group test
and returns individually resolved final strengths, with no finite
temperature.

At temperature $T$ in K the population **per magnetic level** is

$$
p_i=\frac{\exp[-(\bar E_i-\bar E_0)/(k_B T)]}
           {\sum_j g_j\exp[-(\bar E_j-\bar E_0)/(k_B T)]}.
$$

At zero temperature share unit population equally among the lowest
group. For an upward gap $\Delta_{ji}$ in Eh define

$$
F_{ij}=\frac23\Delta_{ji}
\sum_{a\in i,b\in j}\sum_{k=x,y,z}|\langle b|\mu_k|a\rangle|^2 .
$$

For `polarization=e`, a real or complex molecular-frame unit vector,
replace the Cartesian sum by
$3|\mathbf e\cdot\langle b|\boldsymbol\mu|a\rangle|^2$.
The electric-field convention is $\mathbf e\,e^{-i\omega t}$ for
the positive-frequency component. Averaging three orthogonal linear
polarizations recovers the isotropic result. Summing complete
sublevel groups preserves invariance to degenerate basis rotations.

The returned `initial` and `final` arrays contain zero-based indices
of the first member in each group. The corresponding `initial_count`
and `final_count` give their sizes. `energy` and `energy_ev` are gaps.
`populations` follows the mixed-level order. The dimensionless sticks
`f_absorption`, `f_stimulated` and `f_length` contain respectively
$p_i F_{ij}$, $p_j F_{ij}$ and their difference. The net strength uses
`expm1` at finite temperature to avoid cancellation for small gaps.
Only the selected levels contribute to the partition function.
Boltzmann weighting assumes thermal electronic equilibrium.

`spectrum(grid_ev, fwhm_ev=.1, temperature=0., tol=1e-10,
polarization=None, device="auto")` broadens the net sticks with
unit-area Gaussians on a real eV grid. The return is a host array
of oscillator-strength density per eV. This model describes electronic
length-gauge E1 transitions. It contains no vibrational structure,
magnetic-dipole or quadrupole intensity, or microscopic relaxation
dynamics. The [optional dipolar spin–spin interaction](M3_SOC_PROJECTED_SSC.md)
modifies the levels and mixed-state dipoles used for these spectra.

## Validation

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.soc_projection
python -m pytest -q tests/test_soc_projection.py tests/test_soc_multiplets.py tests/test_soc_response.py
python -m benchmarks.soc_projection --timing
```

The timing mode requires CUDA. The small determinant benchmark
constructs every determinant at the given electron number. For
methylene in STO-3G there are $\binom{14}{8}=3003$. It applies

$$
\prod_{J=S+1}^{S_{\max}}
\left[I-\frac{S_-S_+}{J(J+1)-S(S+1)}\right]
$$

at fixed $M=S$, then generates all magnetic components using
normalized lowering. It independently sums the point-nucleus
one-electron terms and contracts the explicit four-index
`int2e_p1vxp1` tensor for SOMF. Both routes use PySCF's libcint
integrals. The benchmark builds the Pauli spin operator, E1 strings
and antisymmetrized electron pairs in determinant space. It checks
the raw Gram and Hamiltonian matrices before applying the reported
`transform`, then checks orthogonality, the spin-free diagonal, every
signed complex operator element and the mixed levels. It bypasses
the production rotation quadrature and spin tensor expansion.

For the example above, three quadrature nodes give 12 magnetic
levels. On the CPU, over both energy models the maximum discrepancies are

| Quantity | Maximum absolute difference |
| --- | ---: |
| Projected Gram matrix | 1.78e−15 |
| Residual raising amplitude | 1.02e−16 |
| Orthonormal magnetic-state overlap | 4.22e−15 |
| Signed SOC, Eh | 2.44e−19 |
| E1, a.u. | 5.38e−15 |
| Raw projected Hamiltonian, Eh | 2.88e−14 |
| Diagonalized spin-free Hamiltonian, Eh | 2.89e−14 |
| Mixed eigenvalue, Eh | 1.00e−15 |

Keeping the original TDA energies isolates the projector effect
in the [screened methylene control](M3_SOC_MULTIPLETS.md#sensitivity-to-accepted-spin-contamination).
The maximum changes are $2.40455\times10^{-6}$ Eh
(**0.52774 cm⁻¹**) in SOC, $5.77859\times10^{-4}$ a.u. in E1 and
$7.10274\times10^{-10}$ Eh in a mixed level. The projected-HF model
also shifts the reference by $-0.00318986$ Eh from UHF. The fourth
mixed level above the lowest moves from 17930.76 to 17075.73 cm⁻¹
when changing the spin-free energy model. This is a distinct effect
from projecting the operators.

### Selected-space convergence

The same geometry provides a stringent limitation. Vary only the
singlet generators (`lower`) and use `energy_model="projected_hf"`
with `drop_linear=True`. The lowest singlet spin-free total energy
is a variational upper bound on the singlet FCI result.

| Lower roots | Retained rank | Total, Eh | Above FCI, Eh |
| --- | ---: | ---: | ---: |
| 2 | 1 | −38.3602426023 | 0.036267206 |
| 2, 3 | 2 | −38.3602426023 | 0.036267206 |
| 1 through 6 | 6 | −38.3602428159 | 0.036266992 |
| 1 through 20 | 19 | −38.3602612060 | 0.036248602 |
| Singlet FCI | 490 | −38.3965098079 | 0 |

PySCF `direct_spin0` provides the independent FCI energy, with a
separate spin-square check. The 20 spin-lowering generators have
one null combination. Their 19 surviving directions provide only
part of the 490-dimensional singlet space. They leave a substantial
energy error even after exact projection. A separate three-hydrogen
STO-3G test reaches the complete one-dimensional quartet space and
reproduces its exact high-spin determinant energy.

On the A100, the same 12 levels gave maximum signed SOC, E1 and raw
Hamiltonian errors of 1.30e−18 Eh, 5.08e−15 a.u. and 2.49e−13 Eh
against the independent construction. With all 20 singlet generators
and explicit rank reduction the maximum errors were 2.81e−18 Eh,
5.08e−15 a.u. and 2.57e−13 Eh. A Gaussian broadening stress test at
100,000 K on 4096 points over 0–20 eV differed by 2.78e−17 per eV
between CPU and GPU on the same mixed levels. The high temperature
exercises many pairs, without assuming the state space is sufficient
for a physical population prediction.

Other tests exercise half-integer spins and Kramers pairs in lithium,
a boron quartet with both its doublet and sextet neighbours, rotation
and translation of the molecule with the incident polarization,
PBE0 UKS with a multicollinear kernel, a heavily contaminated root,
additional quadrature nodes, nonorthogonal and rotated input groups,
polarized and thermally weighted strengths, Gaussian area, missing
spin weight, mismatched SCF energy, rank reduction, nonsymmetric JK
and the direct and cached integral paths on CPU and GPU.

### Native comparison boundary

The [ORCA 7.0.0 controls](M3_SOC_MULTIPLETS.md#native-orca-700-controls)
compare signed spin-free UHF-CIS and UKS-TDA data in the native
methylene examples. That CIS/TDA executable rejects `SF true` with
`DoSOC true` at its input check, and also rejects triplet-reference
`DoSOC true` with `SF false`. These checks are specific to that module
and version. The projected operator, selected projected-HF energies
and thermal spectra here are Electrolites extensions. The determinant
and FCI comparisons above supply their numerical references.

## CPU and CUDA costs

The input orbitals determine the TDA and projection backend. The
CUDA path runs the dense response construction, TDA eigensystems,
rotated overlaps, operator contractions and projected-HF JK on
the device. Spin and symmetry checks transfer small arrays or scalars.
Final metric and state-interaction diagonalizations, thermal grouping
and returned arrays are on the host. The exact SOMF two-electron
backend is independently selected by `somf_device`. AO dipoles,
one-electron SOC and the small-system in-core AO repulsion integrals
come from the host. Gaussian broadening follows `metadata["backend"]`
unless `device="cpu"` or `"gpu"` is specified.

Projection uses one occupied inverse per node and a batch of singles
columns. For $r$ generators and $n$ spatial orbitals, its storage
before magnetic expansion scales as $O(rn^2+r^2)$ plus the integral
builder. Dense TDA pair matrices and the final dense magnetic
eigenproblem have separate quadratic storage costs. The optional
projected-HF engine reuses two dense spatial AO contractions if
their combined $16n_{\rm AO}^4$ bytes fit 128 MiB, 10% of the
specified molecular memory budget and, on a GPU, 10% of free device
memory. Otherwise it calls the backend's direct JK with `hermi=0`.
`metadata["jk"]` records `"incore"`, `"direct"` or `None`.

### Synchronized measurements

Methylene, PySCF 2.13.0 and GPU4PySCF 1.8.1, one host BLAS/OpenMP
thread and one shared NVIDIA A100. Times are seconds on the same SCF
orbitals. Both device boundaries are synchronized. SCF and conversion
are excluded. The first device call for each case can include
initialization. Warm means a second call in that process. Projection
includes SOMF, metric and state-interaction work. Timing excludes
spectral plotting. These are individual observations.

| Model and basis | AO | Magnetic levels | CPU total | GPU first | GPU warm | CPU projection | GPU warm projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UHF TDA, def2-SVP | 24 | 13 | 0.169 | 20.831 | 5.210 | 0.031 | 1.334 |
| PBE0 mcol TDA, def2-SVP | 24 | 13 | 1.929 | 6.684 | 6.186 | 0.031 | 1.512 |
| UHF projected HF, def2-TZVP | 43 | 75 | 2.682 | 25.511 | 24.380 | 0.462 | 4.772 |
| DF-UHF TDA, def2-QZVP | 117 | 13 | 128.854 | 5.392 | 0.347 | 0.028 | 0.048 |

All rows use four projection nodes. The first three rows use
conventional response and exact SOMF with CPU or GPU integrals
explicitly selected for the measurement. `somf_device="auto"` keeps
the exact integral builder on the CPU for these small molecules.
The last row uses `def2-universal-jkfit` for density fitting and
`method="1e"`. The 13-level examples use `states=1, lower=[2,3],
higher=1`. The 75-level case selects roots 1–8, 2–9 and 1–8
respectively. Repeat it separately with
`python -m benchmarks.soc_projection --hf-only`.

The 75-level case gave maximum differences of 2.12e−12 Eh in energy,
1.14e−10 cm⁻¹ in the root-pair SOC norms and 8.82e−13 in the total
net strength at 300 K. Direct JK on this same case took 1.411 s (CPU)
and 10.012 s (warm A100) for the projection step before bounded
integral reuse. Even with reuse, the small conventional calculations
are faster on one CPU thread.

The 117-AO calculation has 902, 570 and 336
TDA pairs. Its largest CPU–GPU energy difference was
$8.28\times10^{-14}$ Eh. The full determinant sector would have
$\binom{234}{8}=197{,}549{,}185{,}007{,}889$ columns. Acceleration
in this example comes from the density-fitted TDA solution. The
small projected operator calculation itself runs faster on the CPU.

# High-spin ROHF CIS and RPA

The `rohf_cis` module computes spin-conserving vertical excitations from
a converged high-spin ROHF determinant. It includes all independent
spin-scalar orbital rotations. It works with conventional or density-fitted
PySCF and GPU4PySCF references. Import the module directly or use
`electrolites.enable('rohf_cis')`. It leaves `mf.TDA()` and `mf.TDHF()`
untouched.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rohf_cis

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            basis='def2-svp', spin=1, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
cis = rohf_cis.analyze(mf, nroots=6)
rpa = rohf_cis.analyze(mf, nroots=6, tda=False)
print(np.column_stack((cis['energy_ev'], rpa['energy_ev'], rpa['f_length'])))
grid = np.linspace(0., 20., 1001)
profile = rohf_cis.spectrum(rpa, grid, fwhm_ev=.2)
```

For GPU execution, import `scf` from `gpu4pyscf` before constructing the
solver. For fitted J/K, call `.density_fit(auxbasis='def2-universal-jkfit')`
before `.run()`. Use the same SCF object for the response. The one-electron
property integrals come from the host. The response matrices, eigensolver
and transition contractions use the SCF array backend.

* `analyze` returns NumPy arrays. The rows of `x` and `y` are states in
  increasing energy. `energy` is in Hartree, `energy_ev` in eV. `dipole`
  and `velocity` are real matrix elements in atomic units in the
  [one-photon convention](M3_OPS.md). `f_length` and `f_velocity` are
  dimensionless. Compare sums over degeneracies. Individual vectors
  within an exactly degenerate space can rotate.
* Pass `multipoles=True` for ECD and the second-order expansion or
  `semiclassical=True` for plane waves. The origin defaults to the
  nuclear charge center. `spectrum` uses normalized Gaussians per eV.
* `matrices(mf)` returns `a` and `b` on the SCF device in Hartree. Both
  calls return the zero-based NumPy `pairs` and `occupation_difference`.
  The two columns of `pairs` are donor and acceptor. `orbwin=(lo,hi,start,stop)`
  restricts them to two inclusive intervals. In the last three positions
  `-1` leaves that bound open. For this NH₂ example `(4,-1,-1,-1)`
  selects only excitations out of the singly occupied orbital. The full
  reference still supplies both Fock matrices and the stationarity check.
* The basis must be real, spherical, molecular and all-electron in
  vacuum, with integer occupations 2, 1 and 0 and positive spin. ROKS,
  general configuration averages, low-spin coupling of open shells,
  spin flips, SOC, ROCIS and nuclear derivatives lie outside this model.
  The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#restricted-open-shell-hartree-fock-references)
  describes a broader ROHF reference space. The separate
  [ROCIS method](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
  has its own configuration space.

## Equations

Let D, S and V denote doubly occupied, singly occupied (all alpha)
and virtual orbitals. The independent directions are D → S, D → V and
S → V. For a pair $p=(i,a)$, define $w_p=n_i-n_a>0$ and

$$
E_{ai}=\sum_\sigma c^\dagger_{a\sigma}c_{i\sigma},\qquad
T_p=E_{ai}/\sqrt{w_p},\qquad |p\rangle=T_p|0\rangle .
$$

The states are orthonormal and retain the reference spin because each
$E_{ai}$ commutes with total spin. D → S acts on beta, S → V on alpha,
and D → V is an equal normalized sum. At stationarity the quadratic
energy for the unitary generator $\sum_p(z_pT_p-z_p^*T_p^\dagger)$ is
$z^\dagger A z+\mathrm{Re}(z^T B z)$. With $H'=H-E_0$,

$$
A_{pq}=\langle p|H'|q\rangle,\qquad
B_{pq}=\tfrac12\langle 0|(T_p^\dagger T_q^\dagger+
T_q^\dagger T_p^\dagger)H'|0\rangle .
$$

Both lowering operators annihilate the reference when acting to the
right. Commutators that reduce to single rotations contribute zero at
a stationary ROHF determinant. Real and imaginary displacements therefore
probe $A+B$ and $A-B$ independently.

The implementation builds both physical spin Focks from the density.
Within each spin it uses the full occupied and virtual Fock blocks.
It never needs the eigenvalues of a chosen effective ROHF Fock.
For each spatial pair, a nonsymmetric J/K call supplies the Coulomb
term and both orderings of exchange. The spin weight is
$(n_{i\sigma}-n_{a\sigma})/\sqrt{w_p}$. There is an additional term
in $B$ when D → S and S → V share the same open orbital. See the
[derivation and ORCA comparison](ORCA7_DISCREPANCIES.md#high-spin-rohf-cis-and-rpa).

CIS diagonalizes $A$. Full RPA factors $A+B=LL^T$ and $A-B=RR^T$ on
their positive subspaces. From $L^T R=U\omega V^T$ the solver forms

$$
X+Y=RV\omega^{-1/2},\qquad X-Y=LU\omega^{-1/2}.
$$

It checks both coupled equations and $X^TX-Y^TY=I$ before transposing
the amplitudes for output. Electric moments use $\sqrt{w_p}(X+Y)$ and
velocity moments use $\sqrt{w_p}(X-Y)$. `orbital_residual` measures the
largest absolute spin-summed occupation-weighted Fock difference.
`stationarity_tol` defaults to $10^{-6}$ Hartree. `stability` gives the
minimum eigenvalue of each tested block. Eigenvalues below
`-zero_tol` raise, and `skipped_modes` counts excluded null modes.
The default `zero_tol` is $10^{-7}$ Hartree. The code reports
`root_residual` and `metric_error` and rejects inconsistent solutions.

## Cost and checks

For $m=DS+DV+SV$ pairs before windowing, dense diagonalization costs
$O(m^3)$ time and $O(m^2)$ memory. `nroots` limits output and property
work. `block_size` controls how many AO transition densities are passed
to J/K at once. `max_memory` in MB defaults to the SCF setting and
guards the estimated response workspace (`workspace_mb`). SCF integral
caches, solver library work buffers and optional property integrals
need additional memory. Use small systems or explicit orbital windows.

```bash
python -m pytest -q tests/test_rohf_cis.py
python -m pytest -q tests/test_rohf_cis_gpu.py
python -m benchmarks.rohf_cis tiny/h3 tiny/h4 base/nh2 high/oh
```

Seven STO-3G cases check both blocks against full determinant contractions
and every independent mixed orbital curvature. Tests also cover rotations
within equal-occupation blocks, permutations of orbitals, one-electron
spectra, a null mode, an instability and origin translation. GPU tests
compare matrices on identical MO axes, then compare independent CPU and
GPU SCF calculations for NH₂ and triplet CH₂ with both direct and fitted
J/K. The [diagnostic benchmark](../benchmarks/rohf_cis.py) alone evaluates
the alternative placement of the shared-orbital term.

## Measured RPA costs

Six roots with dipole strengths were computed on Perlmutter using four
host threads (AMD EPYC 7763) and, for GPU rows, one A100-SXM4-40GB.
NH₂/def2-SVP has 24 AOs and 99 pairs. Triplet CH₂/def2-TZVP has 43
AOs and 196 pairs. Each row used a fresh Python process and two SCF
and response calculations. The first total includes first-use costs
after imports, molecule construction and device initialization. The
remaining times are from the second calculation. GPU stages synchronize
on entry and exit. All times are seconds. Peak host RSS and the
largest per-process GPU sample over both calls are in MiB. The latter
uses `nvidia-smi` at 20 ms intervals and can miss short-lived peaks.

| System | Backend | First total | SCF | Build | Solve | Moments | Warm total | RSS | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NH₂ | CPU | 1.604 | .072 | .013 | .0038 | .0004 | .090 | 110 | — |
| NH₂ | GPU | 12.812 | 5.121 | 1.948 | .0149 | .0015 | 7.085 | 1182 | 1600 |
| NH₂ | GPU fast J/K | 8.578 | .433 | .162 | .0162 | .0014 | .613 | 1208 | 2368 |
| NH₂ | CPU DF | .666 | .082 | .030 | .0036 | .0003 | .116 | 111 | — |
| NH₂ | GPU DF | 3.035 | .259 | .070 | .0184 | .0014 | .350 | 1190 | 612 |
| CH₂ | CPU | .788 | .121 | .153 | .0127 | .0007 | .288 | 117 | — |
| CH₂ | GPU | 27.273 | 16.340 | 8.587 | .0258 | .0015 | 24.954 | 1202 | 1614 |
| CH₂ | GPU fast J/K | 5.985 | .821 | .674 | .0260 | .0017 | 1.524 | 1249 | 2388 |
| CH₂ | CPU DF | .648 | .104 | .175 | .0124 | .0005 | .292 | 120 | — |
| CH₂ | GPU DF | 3.862 | .336 | .652 | .0254 | .0015 | 1.016 | 1215 | 612 |

For both small systems CPU execution was fastest. GPU matrix construction
dominated the response time. The optional `fastj`, `fastk` and `fastjk`
patches reduced that cost. These single-node samples give no estimate
of a size crossover. With like integrals, the largest warm CPU/GPU
differences were $1.06\times10^{-9}$ Hartree in excitation energy and
$1.0\times10^{-9}$ in oscillator strength. Fitting with
`def2-universal-jkfit` shifted the energies by up to
$1.47\times10^{-5}$ Hartree relative to conventional integrals.

Run the [timing driver](../benchmarks/rohf_cis_cost.py) with four
threads for each configuration. Replace `nh2` by `ch2` for the larger
basis.

```bash
python -m benchmarks.rohf_cis_cost nh2
python -m benchmarks.rohf_cis_cost nh2 --gpu
python -m benchmarks.rohf_cis_cost nh2 --gpu --fast
python -m benchmarks.rohf_cis_cost nh2 --fit
python -m benchmarks.rohf_cis_cost nh2 --gpu --fit
```

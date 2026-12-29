# D09 GPU grid response for RPA gradients

`RPA.gradient(grid_response=True)` includes the derivative of the
Kohn–Sham quadrature on a GPU4PySCF reference. The return value is a NumPy
array in Eh/Bohr, with one row per atom. The default remains `False`.
For HF references the flag has no effect. See [RPA](M3_RPA.md) for the
energy, relaxed density, exchange and RI terms.

```python
from pyscf import gto
from gpu4pyscf import dft
from electrolites.rpa import RPA

mol = gto.M(atom='N 0 0 0; H .05 .80 .60; H 0 -.82 .63',
            basis='6-31g', spin=1, verbose=0)
mf = dft.UKS(mol, xc='tpss')
mf.grids.level = 1
mf.small_rho_cutoff = 0
mf.conv_tol_grad, mf.max_cycle = 1e-9, 200
mf.run(conv_tol=1e-13)
mp = RPA(mf, frozen=1).run()
print(mp.gradient(grid_response=True))
```

## Differentiated quantity

The total energy contains HF exchange and RPA correlation evaluated on
the reference orbitals. Its stationary Lagrangian contains the relaxed
*difference* density $P$ contracted with the reference Fock matrix. This
leaves one semilocal XC term to differentiate at fixed AO densities,

$$
L_\mathrm{xc} = \sum_\sigma P_\sigma : V_{\mathrm{xc},\sigma}[D]
               = \sum_g w_g\,v(q_g)^T r_g .
$$

$D$ is the SCF density, $q$ its local density variables and $r$ the same
linear map applied to $P$. Stack both spins for UKS. For RKS, both
arguments are spin sums, twice the one-spin arrays in the RPA solver.
Include $\rho$, then $\nabla \rho$ for GGA, and
$\tau=\tfrac12\sum_{ij}D_{ij}\nabla\phi_i\cdot\nabla\phi_j$ for
kinetic-energy-density meta-GGA. The potential $v$ and Hessian $f$ are
derivatives of the XC energy per volume in those Cartesian variables.

$$
L_\mathrm{xc}^{X}=\sum_g \left\{
w_g\left[v_g^T r_g^{X}+(f_g r_g)^T q_g^{X}\right]
+ w_g^{X} v_g^T r_g \right\} .
$$

The spin off-diagonal blocks of $f$ enter before the spin sum.
There is no separate KS ground-state XC energy gradient in this term.
A σ-functional or a different frozen core changes $P$ through the
existing response equations.

For a point on atom $B$ and a basis function on atom $A$, the spatial
derivative with respect to a displacement of atom $C$ carries
$\delta_{BC}-\delta_{AC}$. The same relation applies to the first
spatial AO derivatives in GGA and $\tau$. This needs AO derivatives
through order two. We accumulate the two signs by point owner and AO
center independently. The total partition derivative $w_g^X$ already
includes the motion of the point in the partition.

The point and weight product rule is given by
[Shang and Yang, Eq. 5](https://arxiv.org/pdf/1801.00166#page=7). For the
Becke partition see [Bykov, Appendix D, pp. 146–149](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/6052/3531.pdf?sequence=1#page=170).
The mixed derivative above follows directly from the implemented RPA
Lagrangian. [ORCA 7 `3.9.1, Eqs. 3.38–3.40](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/rpa.html)
describe the RI-RPA energy. The frequency quadrature in that energy is
independent of the real-space grid discussed here.

## Device execution and boundary

- `electrolites._rpa_grid` uses the same AO, density and spatial
  derivative contractions as `_td_grid`. GPU4PySCF computes $v$ and $f$
  with GPU libxc and the weight derivatives with `get_dweight_dA`. AO
  values, local densities, XC kernels and spatial reductions stay on the
  device. Only the atomwise XC result and scalar checks need to reach the
  host. The rest of the RPA workflow retains its existing host/device
  boundary.
- Blocks contain up to 8192 retained points and shrink with available
  device memory. With $b$ points, the main AO and weight intermediates
  scale as $O(b\,n_\mathrm{AO})$ and $O(b\,n_\mathrm{atom})$.
  The CPHF response and the RI arrays keep their own memory requirements.
- Supported grid rules are GPU4PySCF atom-centered quadratures with
  original Becke or Stratmann partitioning and Treutler or no radius
  adjustment. The GPU partition kernel checks the stored weights using
  the actual coordinates, owners and raw quadrature weights. Inconsistent
  weights, missing metadata, invalid padding or unsupported partitions
  raise errors. Padding can have a valid atom index or −1. A genuine
  point whose partitioned weight vanishes is retained.
- Angular pruning is supported. Density pruning is differentiated with
  the **retained set held fixed**. Crossing a discrete pruning threshold
  can change that set. Use `small_rho_cutoff = 0` before the SCF for
  smooth displacement checks. Keep the SCF grid and response grid
  identical. Re-converge the reference after changing grid settings,
  particularly when converting between CPU and GPU objects that may
  rebuild grids.
- The GPU moving-grid path requires GPU libxc kernels for every component.
  It excludes Laplacian-dependent meta-GGAs, nonlocal correlation and
  custom partitions. Exact exchange, including range separation, still
  uses the separate JK derivative code. All base RPA restrictions apply.

## Reproduction and diagnostics

```bash
python -m pytest -q tests/test_rpa_grid_gpu.py
python benchmarks/rpa_grid.py --output gpu.json
python benchmarks/rpa_grid.py --cpu-control --component all --tol-grad 1e-11 \
    --case r-pbe-sigma --case u-tpss --output cpu.json
```

The tests use the full host/GPU gradient vector on identical orbitals
for H₂O and H₂O⁺ (6-31G, grid level 1), including LDA/VWN, PBE, PBE0,
TPSS and CAM-B3LYP. A separate comparison uses arbitrary indefinite
symmetric $P$ matrices. The padded, sorted grid is cut into odd-sized
blocks of at most 1037 active points. The tests disable conversion to
host XC during the comparison and recheck the default gradient after
moving-grid evaluation.

A second check uses **only** GPU4PySCF `nr_rks` at displaced geometries
to compute $P:V_\mathrm{xc}[D]$ for fixed $D,P$. The test varies
partition, radius adjustment and grid layout. On water/PBE the largest
absolute error in $d/dy_{\mathrm{H2}}$ over 16 combinations was below
$1.8\times 10^{-13}$ Eh/Bohr with fourth-order extrapolation from
0.002 and 0.001 Bohr. For original Becke and Treutler adjustment, all
three layouts without density pruning (global sort, per-atom sort and unsorted) give
−0.0098262594834 Eh/Bohr. A density threshold of $10^{-3}$ retained 7872
points before padding and changed this derivative to −0.0098263119123.
The displaced evaluations use exactly the retained subset. This check
can distinguish an unintended reconstruction of a discarded grid.

`benchmarks/rpa_grid.py` performs new SCFs and RPA energies at the
displaced geometries. The GPU run also solves the host SCF independently
at the central geometry. Each JSON entry stores the analytic and
fixed-grid gradients and every displaced energy. The coordinates are
in Å in the input, and in Bohr at displacement. For steps $h=0.004$,
$0.002$ and $0.001$ Bohr, compute
$D(h)=[E(h)-E(-h)]/(2h)$ and
$R(h)=[4D(h/2)-D(h)]/3$. All displacements use fresh atom-centered
grids. Only the checks use finite differences.

### Independent full-vector controls

At 6-31G and level 1 with ordinary angular pruning, no density cutoff
and `conv_tol=1e-13`, the following are maxima over all nine Cartesian
components on the CPU. Columns give absolute errors against
$R(0.004)$ and $R(0.002)$, in Eh/Bohr. Tightening the orbital gradient
tolerance reduces the SCF noise in the displaced energies.

| System | `conv_tol_grad` | Moving, 0.004 | Moving, 0.002 | Fixed, 0.002 |
|---|---:|---:|---:|---:|
| H₂O PBE_S1 | 1e-9 | 9.49e-9 | 1.42e-8 | 2.89e-6 |
| H₂O PBE_S1 | 1e-11 | 4.21e-10 | 3.46e-10 | 2.89e-6 |
| NH₂ TPSS, frozen core | 1e-9 | 1.92e-9 | 3.07e-9 | 7.77e-6 |
| NH₂ TPSS, frozen core | 1e-11 | 2.87e-10 | 4.31e-10 | 7.77e-6 |

### Native GPU references

GPU4PySCF 1.8.1, CuPy 14.0.1 and PySCF 2.13.0 on an A100. The RKS cases
use H₂O and the UKS cases NH₂. For each geometry the benchmark opens
with a fresh device DIIS solve to `conv_tol=1e-11` and
`conv_tol_grad=1e-7`, then applies [SmartSCF](M1_SMARTSCF.md) local
orbital Newton iterations to a gradient norm of at most $10^{-10}$
without a stability search. This combination belongs to the benchmark.
The production gradient takes the converged SCF object as given.

The table shows the second H atom's $y$ derivative, the maximum grid
correction over all nine components, the independent CPU/GPU gradient
difference over those components and two absolute errors for the
selected derivative against GPU total energies. All values use Eh/Bohr.

| Reference and options | GPU $g_y$ | Max correction | Max GPU–CPU | $R(0.004)$ | $R(0.002)$ |
|---|---:|---:|---:|---:|---:|
| RKS LDA/VWN | −0.034560403257 | 4.15e-6 | 8.90e-13 | 1.98e-11 | 2.05e-10 |
| UKS LDA/VWN | +0.010839692290 | 9.93e-7 | 8.64e-13 | 1.23e-10 | 2.37e-11 |
| RKS PBE_S1 | −0.032339559950 | 2.89e-6 | 8.27e-13 | 8.65e-11 | 1.78e-11 |
| DF-UKS PBE0, frozen core | +0.007721122569 | 3.45e-6 | 1.28e-11 | 3.33e-11 | 1.66e-10 |
| RKS TPSS, fitted exchange energy | −0.033820083059 | 1.17e-5 | 1.13e-12 | 6.03e-12 | 4.41e-10 |
| UKS TPSS, frozen core | +0.010309883831 | 7.77e-6 | 6.75e-13 | 6.63e-11 | 2.82e-10 |
| UKS CAM-B3LYP | +0.005270683118 | 1.25e-6 | 2.84e-12 | 8.82e-11 | 1.60e-11 |

All 49 GPU SCFs took one Newton correction with a largest final orbital
gradient norm of $2.25\times10^{-11}$. The largest relative Z residual was
$9.43\times10^{-12}$. The gradient summed over atoms was below
$2\times10^{-14}$ Eh/Bohr in each direction. Across both full-vector
CPU checks with `conv_tol_grad=1e-11`, the maximum deviation of the
**GPU** analytic gradients from displaced **CPU** energies was below
$4.32\times10^{-10}$ Eh/Bohr.

The test suite also checks the full RPA derivative on density-pruned
water/PBE with a fixed selection at the displaced points. Another test
uses $P_\alpha=-P_\beta$ in UKS TPSS and compares to independent
`nr_uks` potential differences. UKS H₂⁺ and triplet H₂ have no occupied
β orbitals. For these two systems in 6-31G, the maximum discrepancy
between GPU and host gradients on identical orbitals for LDA/VWN, PBE
and TPSS was $9.5\times10^{-15}$ Eh/Bohr.

### Tight SCF control

```bash
python -c 'from benchmarks.rpa_grid import diagnose_lda; diagnose_lda()'
```

With ordinary GPU4PySCF 1.8.1 DIIS, the displaced LDA water case exposed
a sensitivity to incremental Fock builds. At each displacement below,
use the same 6-31G/level-1 settings as the benchmark. Demand an energy
change below $10^{-13}$ Eh and an orbital norm below $10^{-9}$. After
the last cycle, hold its AO density fixed and recompute `get_veff` without
a previous density or potential. Compare to a run that rebuilds this
potential on every cycle.

| Second H, Δy (Bohr) | Build | DIIS cycles | Last ΔE (Eh) | Last orbital norm | E minus fresh E (Eh) | Fresh orbital norm |
|---:|---|---:|---:|---:|---:|---:|
| −0.002 | Incremental | 200, failed | 3.752e-12 | 8.507e-12 | 2.913e-10 | 2.092e-10 |
| −0.002 | Full | 13, converged | 0 | 8.845e-10 | 0 | 8.845e-10 |
| +0.002 | Incremental | 200, failed | 2.188e-12 | 7.255e-12 | 3.074e-10 | 2.107e-10 |
| +0.002 | Full | 13, converged | −1.421e-14 | 9.969e-10 | 0 | 9.969e-10 |

The [RKS potential builder](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/dft/rks.py#L112-L142)
uses a density increment when the previous Coulomb potential is
available. [The Hartree energy update](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/scf/hf.py#L123-L138)
can also use its previous value. Rebuilding both at the same density
isolates the dependence on this path in this example. It does not
identify which numerical operation causes the drift. One local Newton
step from each final determinant gave energies within $4\times10^{-14}$
Eh of each other for each displacement. The benchmark excludes
unconverged energies. No change to global SCF defaults is needed.

### Comparison with the existing ORCA 7 archive

```bash
python -c 'from benchmarks.rpa_grid import compare_archive; compare_archive()'
```

This uses the [stored ORCA 7.0.0 values](../benchmarks/data/rpa_orca7.json)
and [existing input generator](../benchmarks/rpa.py), with def2-SVP and
its correlation fitting basis. Use the same central reference orbitals
in both implementations of the Electrolites gradient and an unpruned
99 × 590 real-space grid per atom. Entries are maximum absolute
component differences in Eh/Bohr. The grid column compares the two
GPU settings on that same dense grid.

| Case | GPU vs CPU | Grid correction | GPU vs ORCA |
|---|---:|---:|---:|
| H₂O PBE | 3.508e-13 | 4.894e-9 | 6.078e-7 |
| NH₂ PBE | 3.129e-13 | 7.728e-9 | 6.161e-7 |
| H₂O PBE_S1 | 3.189e-13 | 3.896e-9 | 8.277e-7 |
| H₂O TPSS_W1 | 2.989e-13 | 1.261e-7 | 1.021e-5 |

In these four comparisons the maximum grid correction is at most 1.3%
of the maximum difference from ORCA. Switching on grid motion on this
dense grid cannot account for the earlier discrepancies. These four controls hold ORCA's settings fixed.
An independent [SCF and response grid comparison](M3_RPA_PCM.md#scf-and-response-grids)
tests ORCA's reported derivatives against its own displaced energies.

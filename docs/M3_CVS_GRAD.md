# Analytic gradients and tracking for CVS-EE/IP-EOM-CCSD

Use `electrolites.cvs_grad` to differentiate an isolated core excitation
(EE) or core ionization (IP). The energy, gradient and relaxed one-body
density all describe the same [CVS projector](M3_CVS.md). An occupied
orbital selected for a core hole must be **active** in the CCSD ground
state. The projection acts only on the EOM space.

## Usage

```python
from pyscf import gto, scf, cc
from electrolites import cvs_grad

mol = gto.M(atom="O 0 0 0; H .03 .8 .62; H 0 -.82 .59", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-13)
mc = cc.CCSD(mf).run(conv_tol=1e-12, conv_tol_normt=5e-11, max_cycle=180)
ee = cvs_grad.kernel(mc, core=0, sector="EE")
ip = cvs_grad.kernel(mc, core=0, sector="IP")
print(ee.energy, ee.gradient)                 # total excited state
print(ee.omega, ee.relative_gradient)        # excitation
print(ip.omega, ip.relative_gradient)        # ionization
print(ip.core_columns, ip.gap, ip.outside_norm)
```

Energies and gaps are in Eh, nuclear derivatives in Eh/Bohr. For either
sector `omega = energy - reference_energy`. Set `relative=False` when
only the target state is needed. This skips a separate reference gradient
and leaves `relative_gradient` and `difference_dm1` unset. The total
relaxed MO density `dm1` is spin summed for RHF and an alpha/beta pair
otherwise. Its trace is $N$ for EE and $N-1$ for IP. `density_error`
checks the reconstruction of $E_\mathrm{corr}+\omega$ from the
amplitude-relaxed densities.

| Reference | CPU | GPU |
|---|---|---|
| RHF singlet EE, spin-adapted IP | PySCF CCSD, conventional or fitted | Electrolites DFCCSD |
| UHF spin-conserving EE, IP with optional net spin | PySCF UCCSD, conventional or fitted | Electrolites DFUCCSD |
| High-spin ROHF with separate semicanonical spin orbitals | Energy controls only | Electrolites DFUCCSD |

The GPU entry points `mc.eomee_grad(core=...)` and
`mc.ipccsd_grad(core=...)` also accept the CVS options. Omitting `core`
keeps the existing valence methods. Use real, converged molecular HF
and CCSD in vacuum with occupied orbitals first. On CPU, frozen orbitals
are specified by an integer count and the response uses explicit
four-index density blocks. The GPU uses three-index contractions. Frozen
virtuals and spin-flip EE are outside this implementation. For isolated
degenerate manifolds use the separate [matrix derivative](M3_EOM_DEGENERATE.md).

Use zero-based full MO columns including frozen columns in the count.
For example, in the formaldehyde control the O 1s is frozen and C 1s
is `core=1`. A shared index or list selects both spins of an open-shell
reference. A mapping selects each spin independently. In unrestricted IP
`spin="alpha"` selects net alpha removal. With `core=0` an opposite-spin
spectator hole can qualify a 2h1p configuration. With `core={"alpha": 0}`
the alpha hole itself must be in orbital zero. The choice changes both
the energy and derivative.

## Geometry changes

```python
scan = cvs_grad.Scanner(mf, core=0, sector="EE", index=0, nroots=3,
                        threshold=.5, core_threshold=.7, relative=False)
energy, gradient = scan(mol)
print(scan.result.selection, scan.result.core_columns)

from pyscf.geomopt import geometric_solver
converged, final_mol = geometric_solver.kernel(scan, maxsteps=25)
```

For a sequence of separately converged CC objects use
`tracker=cvs_grad.Tracker(index=0)` and an explicit `nroots` in each
`kernel` call. Keep the original core selection, atom order, charge,
spin, sector and frame. On the first successful call the index is the
zero-based position within the requested sector. Later calls use two
checks.

1. Project the last accepted core space into the new active occupied
   orbitals using the cross-geometry AO overlap. Take the canonical
   columns of greatest total weight and check the smallest singular
   value of their overlap with the old core. A tie across the selection
   boundary or a principal cosine below `core_threshold` rejects the step.
2. Compare the complete left and right vectors to all candidates in the
   root window. Transform each hole and particle index with its own
   cross-geometry overlap. Use normalized tensor coordinates for the
   [charged metric](M3_EOM_CHARGED_GRAD.md) and, for restricted EE,
   $\sqrt{2}$ on singles and $\sqrt{2-P_{ab}}$ on doubles. The score is
   the square root of the clipped product of the two signed overlaps.
   The construction also works for IP roots with no 1h amplitude.

Both references advance only after the entire response succeeds. A
failed scanner call leaves `scan.result` at the previous accepted
geometry and sets `scan.converged` to false. Inspect the window and step
size after a rejection. A fixed-index calculation without a tracker
differentiates the current set of canonical columns.

In a pair of LiH molecules 15 Å apart, changing the first bond from
1.50 to 1.60 Å across the second bond at 1.55 Å exchanges the 1s
columns. The single-core scans select column 0 then 1. With both cores
selected, both CPU and A100 EE and IP scans follow root 0 then 1. The
A100 scores on the second geometry were 0.99910 for EE and 0.9999998
for IP. The CPU test also optimizes two small STO-3G examples.
F 1s ionization of HF converged at
1.037475 Å and Li 1s excitation of LiH at 1.539452 Å, each with maximum
gradient below $10^{-6}$ Eh/Bohr. These are scanner tests in a minimal
basis.

## Analytic response

The retained determinants have at least one chosen hole, following
[Coriani and Koch](https://doi.org/10.1063/1.4935712)
([erratum](https://doi.org/10.1063/1.4964714)). There is no perturbative
correction for omitted configurations. Let $P$ be the determinant mask
and $J$ the full active EOM action. In the appropriate spin metric the
stationary functional uses

$$
  E_\text{CCSD}(T)+Z^\top F_\text{CC}(T)
  + L^\top(PJP-\omega)R+\omega ,
  \qquad L^\top R=1,\quad PR=R,\quad PL=L ,
$$

plus orbital constraints. $F_\text{CC}$ contains the ordinary
ground-state equations. The EE contraction uses exact polynomial
coefficient extraction as in [valence EE](M3_EOM_GRAD.md). IP uses the
[zero-interaction spectator embedding](M3_EOM_CHARGED_GRAD.md). Neither
step differentiates displaced geometries. Two terms are essential.

* **Amplitude source.** Away from the CC solution the homogeneous Lambda
  update includes the contraction of $L_2$ with the CC singles residual.
  Its coefficient linear in $R$ contains the **full** $(JR)_1$. Subtract
  this contraction before solving for $Z$. Only $PJR=\omega R$ is
  guaranteed. Using $\omega R_1$ alone loses the discarded singles.
  For example, the NH₂ test with a beta core and net alpha loss has
  $R_1=0$ and $\|(JR)_1\|=0.0393$ Eh.
* **Occupied rotations.** Mixing selected and unselected active holes
  moves $P$. Let $d$ be the amplitude-relaxed correlation density and
  $X^{(2)}$ the two-electron derivative for $dC=C\,U$. With
  $X=2Fd+X^{(2)}$, add to each selected/unselected pair

$$
  \Delta d_{ij}=\Delta d_{ji}
  =-\frac{X_{ij}-X_{ji}}{2(\epsilon_i-\epsilon_j)} .
$$

The HF response potential is symmetric in this occupied block. For
canonical RHF or UHF the corrected entry is simply
$-(X^{(2)}_{ij}-X^{(2)}_{ji})/[2(\epsilon_i-\epsilon_j)]$. On ROHF use
the full spin Fock in $X$ before the common frozen-core and spatial
ROHF response. The subsequent occupied-virtual Z-vector, relaxed
density and overlap derivative all see the corrected density. A
selected/unselected gap below $10^{-7}$ Eh is rejected.

For the first H atom's $y$ component in H₂O/STO-3G, removing the
occupied correction changes the EE gradient by $1.42\times10^{-4}$
Eh/Bohr. Dropping the discarded singles from the source changes it by
$3.19\times10^{-7}$ Eh/Bohr. The right-only energy
derivative agrees with the complete expression within $2\times10^{-9}$
Eh/Bohr.

Small projected problems use a direct eigenproblem (up to 32 EE or
256 IP configurations, subject to the full-vector memory limit).
The direct solver keeps a complete tied group at the upper boundary
and uses both real directions of any roundoff-sized conjugate pair.
Larger problems use matrix-free Davidson. The left solve targets the
right roots. One extra right neighbor, when available, guards the
window edge. `gap` is the nearest separation among computed roots
and is infinite for a one-dimensional problem. A gap at or below
$10^{-8}$ Eh is rejected. Enlarge the window to check root ordering
in dense satellite regions. `right_residual` and `left_residual` are
relative norms **inside** the projected space, each required below
$10^{-7}$ Eh. `outside_norm` reports $\|(1-P)JR\|/\|R\|$ separately.

## Numerical checks

[Independent energy calculations](../benchmarks/cvs_grad.py) apply the
hole tests to unpacked PySCF amplitudes, assemble the projected right
matrix, and diagonalize it without using the gradient solver. The
[archive](../benchmarks/data/cvs_grad) stores 355 STO-3G energy points
over H₂O, NH₂, H₂CO and HCO, including conventional and fitted references.
The ROHF controls semicanonicalize the active spin orbitals afresh at
every point. The correlation fit is cc-pVDZ-RI, with cc-pVDZ-JKFIT in
the ROHF SCF. H₂CO and HCO freeze O 1s while projecting C 1s.

Each state is checked against both total and relative derivatives for
every nuclear coordinate and all three perturbations $h+\lambda r_k$.
For a central derivative $D_h$ use $(4D_h-D_{2h})/3$ with $h=0.001$
Bohr for coordinates and $h=0.0002$ a.u. for fields. Field comparisons
use the electronic operator alone. The table gives maximum absolute
errors over both energy conventions, in Eh/Bohr for nuclei and atomic
units of electric dipole for fields.

| Calculation | States | Nuclear $D_{2h}$ | Nuclear $D_h$ | Nuclear extrapolated | Field extrapolated |
|---|---:|---:|---:|---:|---:|
| CPU, conventional and fitted | 18 | 1.37e-5 | 3.42e-6 | 2.85e-9 | 1.20e-7 |
| A100, fitted H₂O and NH₂ including ROHF | 13 | 1.37e-5 | 3.42e-6 | 3.23e-9 | 1.20e-7 |
| A100, fitted H₂CO and HCO with O 1s frozen | 4 | 3.40e-6 | 8.48e-7 | 3.91e-10 | 3.69e-7 |

The cc-pVDZ EE check uses a separate right-only Davidson solve for
H₂O (1,653 retained amplitudes) and NH₂ (4,333). The maximum conventional
CPU error in the first H atom's $y$ derivative was $5.0\times10^{-10}$
Eh/Bohr across total and relative gradients. Against fitted energies,
the A100 maximum was $6.87\times10^{-10}$ Eh/Bohr. Selecting all holes
in the minimal-basis H₂O and NH₂ tests recovered the existing A100
EE and IP gradients within $1.23\times10^{-12}$ Eh/Bohr.

## ORCA 7.0.0 controls

The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eomcore.html)
describes IP-EOM core ionization and STEOM core excitation. The
[control driver](../benchmarks/cvs_grad_orca.py) uses conventional
all-electron cc-pVDZ with `DoCore`, `DoCVS`, `CVSEP` and `CoreOrb`
set to column zero. The [archive](../benchmarks/data/cvs_grad_orca7.json)
contains 148 converged CVS points, one center and 36 displacements per
system. Another 37 points check the unprojected water core root, and
six center calculations vary solver settings. Energies use the final
total and the CCSD reference because the printed `IROOT` line has only
six decimals. Derivatives use
$h=0.006$ and $2h=0.012$ Bohr with the same extrapolation as above.

| System | Core holes | $\omega$ error, Eh | Max total gradient error | Max relative gradient error |
|---|---|---:|---:|---:|
| H₂O RHF | Both | −3.622e-5 | 3.768e-6 | 3.757e-6 |
| H₂O UHF, alpha loss | Alpha only | +1.616e-8 | 3.422e-8 | 5.834e-8 |
| NH₂ UHF, alpha loss | Alpha only | +2.663e-8 | 4.431e-8 | 1.156e-7 |
| NH₂ UHF, beta loss | Beta only | +2.254e-8 | 2.870e-8 | 1.023e-7 |

Errors are Electrolites minus ORCA. Gradient errors are in Eh/Bohr.
Allowing opposite-spin spectator holes in the three unrestricted
controls shifts the ionization energies by 0.0031–0.0085 Eh and raises
the maximum total gradient differences to 0.00014–0.00069 Eh/Bohr.

With cc-pV5Z-RI fitting in the correlation step, the three direct
unrestricted comparisons to conventional ORCA on A100 give maximum
absolute differences of $3.11\times10^{-6}$ Eh in $\omega$ and
$5.28\times10^{-7}$ Eh/Bohr in total gradients. For RHF water they are
$3.92\times10^{-5}$ Eh and $3.86\times10^{-6}$ Eh/Bohr. Repeating these
four calculations with the same fit on CPU reproduces the A100
ionization energies within $2\times10^{-12}$ Eh. To isolate the larger
RHF difference, the diagnostics below use conventional integrals.

**The RHF discrepancy depends on the projection.** At identical closed-shell
orbitals, unrestricted IP retaining both core spins reproduces the RHF
energy within $2\times10^{-9}$ Eh and gradient within $2\times10^{-8}$
Eh/Bohr. An independent 480-dimensional PySCF right matrix at all 37
water geometries gives maximum differences from the analytic gradient
of $2.01\times10^{-5}$, $5.02\times10^{-6}$ and $5.7\times10^{-10}$
Eh/Bohr for $D_{2h}$, $D_h$ and the extrapolation. The residual against
ORCA survives that independent check.

| RHF right-matrix mask | $\omega$ error vs ORCA, Eh | Max gradient error vs ORCA, Eh/Bohr |
|---|---:|---:|
| At least one core hole | −3.622e-5 | 3.767e-6 |
| All 1h, at least one core hole in 2h1p | +1.491e-5 | 3.720e-6 |
| Exactly one core hole | +4.268e-3 | 1.037e-3 |

Neither alternative explains both discrepancies. Requesting three
roots, checking each root, disabling CIS following, setting
`CVSOrb 0,0` explicitly or requesting both `STol` and `DTol` at
$10^{-12}$ changed the ORCA center energy by at most
$2\times10^{-12}$ Eh. The printed EOM threshold stayed at $10^{-8}$
even in the last probe. With `DoCVS` and `CVSEP` disabled on both the
center and displacements, the dominant 1s root of the complete matrix
differs from ORCA by only $2.18\times10^{-7}$ Eh and
$7.37\times10^{-7}$ Eh/Bohr. This comparison uses finite differences
on both sides.

The [follow-up diagnosis](M3_CVS_IP_PROJECTION.md) identifies an
order-dependent contribution from selected doubles to valence single-hole
rows that reproduces all 19 unpreconditioned ORCA Ritz energies for
this water case within $8.37\times10^{-10}$ Eh. The same rule predicts
the change across an occupied-orbital crossing. It is a diagnostic
model of the external results. The strict CVS definition used here
preserves the pole under relabeling of noncore occupied orbitals.

Three probes are recorded separately from the accepted single points.

* RHF CVS-IP `EnGrad` stopped in `main_driver_gradient_scf.cpp` with
  the MDCI analytic-gradient diagnostic. The table therefore compares
  derivatives of ORCA energies.
* The direct RHF `EOM-CCSD` EE probe exited normally with both printed
  roots zero and 32 nonfinite entries. STEOM has a different effective
  Hamiltonian. The neutral reference here is the independently
  projected PySCF action.
* NH₂ alpha CVS-IP with `DTol 1e-8` printed an MDCI `UHF_Solve` failure
  despite process status zero. Accepted unrestricted controls use
  `DTol 1e-7` and require EOM convergence and normal termination.

## Reproduction

Run from the checkout with the package on the Python path. Use a fresh
scratch directory for new ORCA outputs.

```sh
python -m pytest -q tests/test_cvs_grad.py
python -m benchmarks.cvs_grad
python -m benchmarks.cvs_grad --extended
python -m benchmarks.cvs_grad_orca
python -m benchmarks.cvs_grad_orca --fit cc-pv5z-ri
python -m benchmarks.cvs_grad --gpu
python -m benchmarks.cvs_grad --gpu --extended
python tests/test_cvs_grad_gpu.py
python -m benchmarks.cvs_grad_orca --gpu

python -m benchmarks.cvs_grad --generate "$SCRATCH/cvs-points" --jobs 4
python -m benchmarks.cvs_grad --generate "$SCRATCH/cvs-points" --extended --jobs 4
python -m benchmarks.cvs_grad_orca --water-reference "$SCRATCH/cvs-points/water_ccpvdz.npz" --jobs 4
python -m benchmarks.cvs_grad_orca --generate "$SCRATCH/cvs-orca" --orca "$ORCA_PATH/orca" --jobs 4
python -m benchmarks.cvs_grad_orca --extract "$SCRATCH/cvs-orca" > "$SCRATCH/cvs-orca.json"
```

# Analytic IP/EA-EOM-CCSD gradients and charged-state tracking

[The charged gradient driver](../electrolites/eom_charged_grad.py) returns
the energy, nuclear gradient and relaxed one-electron density of an
isolated ionized or electron-attached state. It accepts the GPU DFCCSD
and DFUCCSD solvers and has a small-system CPU implementation for
conventional and fitted PySCF CCSD. Geometry derivatives use analytic
integral derivatives, CC amplitude multipliers and HF orbital response.

## One geometry

```python
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom='N 0 0 0; H .01 .71 -.60; H .05 -.77 -.58',
            spin=1, basis='cc-pvdz')
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
mc = DFUCCSD(mf, frozen=1, auxbasis='cc-pv5z-ri')
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 150
mc.kernel()
ip = mc.ipccsd_grad(0, spin='alpha')
ea = mc.eaccsd_grad(0, spin='beta')
print(ip.energy, ip.gradient)
print(ip.omega, ip.relative_gradient)
print(-ea.omega, -ea.relative_gradient)
```

`energy` and `gradient` refer to the **total charged state** in Eh and
Eh/Bohr. Both sectors use the same signed difference

$$
\omega = E_{N\pm1} - E_N,\qquad
\nabla\omega = \texttt{gradient} - \texttt{reference\_gradient}.
$$

Thus `omega` is the ionization energy for IP. Use `-omega` and
`-relative_gradient` for the electron affinity and its derivative.
`reference_energy` is the total CCSD energy of the input system.
`dm1` is the relaxed charged-state total density in the full MO basis
including frozen orbitals. RHF returns a spin sum. UHF and high-spin
ROHF return an alpha/beta pair in the CC orbitals. The trace of
`difference_dm1` is −1 for IP or +1 for EA. Set `relative=False` to skip
the second CC and orbital response. In that case `reference_gradient`,
`relative_gradient`, `reference_dm1` and `difference_dm1` are `None`.

For CPU use a real PySCF `cc.CCSD(mf, frozen=1)` on RHF or UHF, optionally
followed by `.density_fit(auxbasis=...)`, then converge CCSD. With any
supported solver, `eom_charged_grad.kernel(mc, 'IP', 0, spin='alpha')`
requests the same calculation as the GPU method above. Omit `spin` for
RHF. The selected spin is the removed or attached electron. The
unrestricted default merges both spin spectra. For closed-shell UHF,
select a spin explicitly to separate the two copies of each root.

## Choosing and following roots

Indices are zero based in ascending order of $\omega$ in the requested
sector. [The solver](../electrolites/_charged_roots.py) projects the
packed 1h + 2h1p or 1p + 2p1h action and its transpose into the requested
spin space. It computes one extra neighbor when possible, including when
`nroots=1`. Very small projected spaces (up to 32 on CPU or 8 on GPU)
use direct diagonalization. Larger ones use paired block Davidson
iterations. The driver matches roots by energy, normalizes the left
vectors against the right vectors and checks both residuals in the
full space. It rejects a selected gap at or below $10^{-8}$ Eh and
relative residual norms at or above $10^{-7}$. The actual residual
norms divided by the vector norms are exposed as `left_residual` and
`right_residual`. `gap` is the closest separation found in the computed
sector. Expand the root window to check assignments in crowded spectra.

```python
from electrolites.eom_charged_grad import ChargedTracker, Scanner, kernel

tracker = ChargedTracker(index=0, threshold=.7)
# For each newly converged mc along a scan
r = kernel(mc, 'EA', spin='beta', tracker=tracker, nroots=3)
print(r.index, r.selection.scores)

# An independent scanner for geometry optimizers
scan = Scanner(mf, 'IP', spin='alpha', nroots=3, frozen=1, relative=False)
energy, gradient = scan(mf.mol)
```

The scanner uses the device of the HF object. Pass `mf.to_gpu()` for
the GPU version. It reoptimizes the reference at each step and stores
the last accepted `Result`. `pyscf.geomopt.geometric_solver.kernel(scan)`
can drive geometry optimization when geomeTRIC is installed.

[The tracker](../electrolites/_charged_tracking.py) compares both
normalized left and right amplitude tensors. It projects each hole and
particle axis separately with cross-geometry MO overlaps
$C_\mathrm{new}^T S_{\mathrm{new,old}} C_\mathrm{old}$ in the matching
orbital class and spin. Same-spin unrestricted pairs have weight 1/2
after unpacking. For a restricted doublet the doubles metric is $2-P$
on the right and its inverse on the Euclidean dual, where $P$ exchanges
the two holes (IP) or two particles (EA). These metrics have eigenvalues
1 and 3 or 1 and 1/3 on the symmetric and antisymmetric subspaces.

The score is the square root of the product of the two projected
cosines, clipped to [0,1]. This preserves a simultaneous phase change
and reciprocal left/right rescaling. Doubles remain available for a
satellite with vanishing singles. This is a root-character diagnostic.
Keep atom order, molecular frame, basis quality and reference model
consistent. A tie within $10^{-10}$ or a score below the threshold
rejects a step. The new reference is saved only after all requested
responses succeed.

## Analytic construction

Let $F(T)$ denote the connected CCSD residual and $A_q(T)$ the charged
EOM action in sector $q$. For $L^T R=1$ the stationary functional is

$$
\mathcal L = E_\mathrm{CCSD} + L^T A_q R
             -\omega(L^T R-1) + Z^T F(T) + \mathcal L_\mathrm{HF}.
$$

Here the CC contraction with $Z$ includes the CC spin metric. The
amplitude multiplier has the additional source
$\partial_T(L^T A_q R)$. The same $Z$ enters the integral derivatives.

[The spectator construction](../electrolites/_charged_space.py) inserts
one empty spectator per spin for IP, or one occupied spectator per spin
for EA. All its physical MO coefficients, Fock elements and ERIs vanish.
Map a single hole to a hole plus the spectator particle, or a single
particle to a particle plus the spectator hole. Map the doubles in the
same way with the fermionic exchange signs of the packed spin blocks.
For example, the restricted IP mapping sets
$R_i^s=r_i$, $R_{ij}^{sa}=r_{ij}^a$ and $R_{ij}^{as}=r_{ji}^a$.
The singlet CC contraction
$2l_1 r_1+l_2(2-P)r_2$ requires the restricted dual to use
$L_1/2$ and $(2+P)L_2/6$ before filling the two placements.

1. Embed $X=T+\widetilde R$ and a purely charged $\widetilde L$.
   A term projected onto physical indices must consume the spectator
   index of $\widetilde L$ exactly once. Each $\widetilde R$ supplies
   one such index. Consequently a single homogeneous CC Lambda action
   at $X$ gives the term linear in $\widetilde R$ on projection.
2. Away from a CC solution the homogeneous update also contains a
   disconnected product of $L_2$ and the singles residual. Remove its
   charged contribution using $(A_qR)_1=\omega R_1$ with the CC spin
   metric. Solve the resulting inhomogeneous CC multiplier equations
   on the original physical amplitudes.
3. Insert $Z$ in the empty physical block of $\widetilde L$. Evaluate
   the amplitude-relaxed CC density at $(X,Z+\widetilde L)$ and retain
   physical indices. Spectator counting selects the reference term
   with $Z$ and the full bilinear $L,R$ term. The charge lives in the
   physical density after the spectator is removed.
4. Contract the densities with the derivative integrals and solve the
   orbital response, including the rotations involving frozen occupied
   orbitals. `density_error` reports the signed reconstruction error of
   $E_\mathrm{corr}+\omega$ from the amplitude-relaxed physical densities.

[CPU](../electrolites/_charged_host.py) uses explicit active-space
two-body densities and the exact or fitted derivative and CPHF routines
in [cc_family_grad](../electrolites/cc_family_grad.py). An approximate
memory check uses `mc.max_memory` in MB. The correlation fit requires a
full-rank Coulomb metric. [GPU](../electrolites/_charged_device.py) uses
the fitted CCSD and UCCSD kernels, contracting the two-body response
directly with the three-index fitting coefficients. The IP left
doubles have a spectator particle, so their bare particle ladder is
zero. EA uses the original physical virtual orbitals in that ladder.
The gradient includes the fitting metric, auxiliary basis and HF
responses. For ROHF the semicanonical multiplier and spatial orbital
response are those of DFUCCSD.

This implementation covers molecular, vacuum, real canonical HF
references with integer occupations and a converged CCSD solution.
Use GPU DFUCCSD for high-spin ROHF. Each spin needs an active occupied
and a virtual orbital. Supply an integer core count on CPU. Frozen
virtuals, local approximations, complex roots and continuum resonance
treatments are outside this implementation. For a core hole see the
[CVS-IP driver](M3_CVS_GRAD.md). For an isolated degenerate cluster,
use the [subspace derivative matrix](M3_EOM_DEGENERATE.md).
An EA energy above the detachment threshold can depend strongly on
the finite basis.

## Verification

Run from the checkout with the desired PySCF and GPU4PySCF environment.
Set `TMPDIR` and `PYSCF_TMPDIR` to writable scratch.

```bash
export PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_eom_charged_grad.py tests/test_eom_grad.py \
    tests/test_eom_tracking.py tests/test_ueom_dyson.py
python tests/test_eom_charged_grad_gpu.py --prepare "$TMPDIR/charged.json" --full --jobs 6
# Run the next command on a GPU
python tests/test_eom_charged_grad_gpu.py --reference "$TMPDIR/charged.json"
```

The [host tests](../tests/test_eom_charged_grad.py) check both charged
actions and their amplitude sources on RHF H₆ and UHF H₅. The tests
use arbitrary left and right vectors with converged and randomly
perturbed CC amplitudes. A unit-step polynomial identity extracts the
exact directional derivative through degree four from independent
PySCF IP/EA actions. This checks signs and normalization without
requiring an eigenvector.

In a two-orbital HeH⁺ example the one- and three-electron doublets
are single determinants. Their independently optimized UHF energies,
gradients and densities agree with the charged CC states to $10^{-8}$
or better. Other checks cover second roots, both spin projections,
independent HF and CC fits, field perturbations, translation and
rotation, rollback, arbitrary occupied and virtual rotations with
zero singles, and a true interchange of root order. In two H₂ molecules
8 Å apart the first bond changes from 0.775 to 0.785 Å across the fixed
0.780 Å bond. Both IP and EA follow the state on the fixed molecule from
index 0 to 1. Optional geomeTRIC tests reach stationary H₂⁺ and H₂⁻
states in STO-3G, verified against separate charged UHF calculations.
Starting at 0.8 Å these optimizations reached 1.06058 Å for H₂⁺ and
1.57970 Å for H₂⁻. Both final gradient maxima were below
$4\times10^{-7}$ Eh/Bohr in this basis.

The [A100 checks](../tests/test_eom_charged_grad_gpu.py) compare the
total and relative gradients and both corresponding density contractions
with five-point derivatives of independent PySCF energies. Each
displacement converges HF and CCSD anew and diagonalizes the full
**right** action on CPU. The step is 0.001 Bohr for coordinates and
0.0001 a.u. for a perturbation $+\epsilon r_k$ to the one-electron
Hamiltonian. The test uses STO-3G water and its cation, cc-pVDZ-RI for
correlation and an additional cc-pVDZ-JKFIT SCF fit only for ROHF.
The two RHF states are second roots. For UHF and ROHF the four states
are the first IP and EA roots of each spin. The largest absolute
differences over total and relative quantities were as follows.

| Reference | Core | States | Energy (Eh) | Nuclear derivative (Eh/Bohr) | Field derivative (a.u.) |
|---|---|---:|---:|---:|---:|
| RHF H₂O | 1 frozen | 2 | 1.43e-13 | 2.35e-10 | 1.05e-8 |
| UHF H₂O⁺ | all electrons | 4 | 4.70e-13 | 4.87e-10 | 2.16e-8 |
| ROHF H₂O⁺ | 1 frozen | 4 | 4.41e-13 | 4.85e-10 | 8.38e-9 |

Across these 180 nuclear and 60 field derivatives, the largest density
energy error was 1.81e-11 Eh. The largest left or right residual was
1.37e-10 Eh. These runs used PySCF 2.13.0 and GPU4PySCF 1.8.1.
The A100 scanner repeated the two-dimer root interchange for IP and
EA. The selected second root scored above 0.999 in both sectors and
the first root below $3\times10^{-6}$. Repeating the response with the
same converged UCCSD object also preserves its original ERI cache.

## Independent ORCA 7.0.0 controls

The input follows the MDCI IP/EA options in ORCA 7 manual section 5.10.
The RHF water IP and EA `EnGrad` probes both exited with code 25 and a
message from `main_driver_gradient_scf.cpp` line 281 stating that the
MDCI analytic gradient is unavailable. This finding applies to those
two MDCI requests. For a cross-program derivative the
[generator](../benchmarks/eom_charged_orca.py) uses separate single
points and checks normal termination, EOM convergence and the assignment
of the printed total energy to the first root. Its
[archive](../benchmarks/data/eom_charged_orca7.json) contains all 312
energy pairs in Eh, including 16 control runs. The 12-decimal total
and 9-decimal CCSD energy support a more precise difference than the
six-decimal `IROOT` output. A five-point stencil with step 0.006 Bohr
covers every Cartesian component. Coordinates are in atom-major order.

```bash
python -m benchmarks.eom_charged_orca
python -m benchmarks.eom_charged_orca --gpu --fit cc-pv5z-ri
# Regenerate in fresh scratch with ORCA 7.0.0 on PATH
python -m benchmarks.eom_charged_orca --probe-engrad "$TMPDIR/charged-probe" \
    --orca "$ORCA_PATH/orca"
python -m benchmarks.eom_charged_orca --generate "$TMPDIR/charged-fd" \
    --orca "$ORCA_PATH/orca" --jobs 6
python -m benchmarks.eom_charged_orca --extract "$TMPDIR/charged-fd"
```

The following maxima use conventional HF, cc-pVDZ and one frozen core.
The GPU column uses cc-pV5Z-RI for the CC fit. The UHF water control
starts from the closed-shell solution and selects alpha. NH₂ is a doublet.

| Case | CPU absolute difference in $\omega$ (Eh) | CPU total gradient (Eh/Bohr) | CPU relative gradient (Eh/Bohr) | GPU total gradient (Eh/Bohr) |
|---|---:|---:|---:|---:|
| H₂O RHF IP | 3.70e-8 | 3.13e-7 | 2.73e-7 | 6.23e-7 |
| H₂O RHF EA | 9.85e-10 | 4.93e-9 | 6.39e-8 | 3.69e-7 |
| H₂O UHF IP | 9.39e-10 | 7.53e-9 | 6.68e-8 | 4.43e-7 |
| H₂O UHF EA | 9.29e-10 | 5.34e-9 | 6.33e-8 | 3.68e-7 |
| NH₂ alpha IP | 4.79e-10 | 6.80e-9 | 1.03e-7 | 1.43e-7 |
| NH₂ beta IP | 2.85e-10 | 7.03e-9 | 1.03e-7 | 6.41e-8 |
| NH₂ alpha EA | 5.81e-10 | 5.69e-9 | 1.02e-7 | 3.04e-7 |
| NH₂ beta EA | 2.94e-5 | 1.84e-5 | 1.84e-5 | 1.85e-5 |

The relative gradient includes the rounding of the CCSD reference
energy. Its last printed digit alone allows up to $1.25\times10^{-7}$
Eh/Bohr in a single derivative with this stencil. The RHF water IP
energy changes by about $2.42\times10^{-7}$ Eh when `CheckEachRoot`
changes. The closed-shell UHF calculation provides a second route.

### NH₂ beta attachment discrepancy

For reproducibility the central input for the outlying case is

```text
! UHF EA-EOM-CCSD cc-pVDZ VeryTightSCF NoSOSCF NoTRAH NoRI NoAutoStart NoSym FrozenCore
%maxcore 1800
%scf
  TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
  TolErr 1e-10 TolG 1e-10 TolX 1e-10
  ConvCheckMode 0 MaxIter 250
end
%mdci
  NRoots 3
  STol 1e-11
  DTol 1e-8
  CheckEachRoot false
  MaxIter 150
  UseQROs false
  DoDyson false
  DoBeta true
end
* xyz 0 2
N 0 0 0
H .01 .71 -.60
H .05 -.77 -.58
*
```

ORCA gives $E_N=-55.714769272$ and $E_{N+1}=-55.663846020475$ Eh,
so $\omega=0.050923251525$ Eh to the printed precision. The conventional
implementation gives $0.050893903264$ Eh. The ground energies agree
within $2\times10^{-9}$ Eh. ORCA reports 94.01% singles and a leading
amplitude of 0.966018 into orbital 4b. The UCCSD right vector has
94.0078% singles and leading magnitude 0.966001. The state characters
are consistent. The other two printed roots are above 0.18 Eh.

Varying `NRoots` from 1 through 5, enabling `CheckEachRoot`, disabling
root homing, setting `EASThrs 0`, requesting rootwise iteration or
disabling `UseCISUpdate` changes the ORCA difference by less than
$8\times10^{-9}$ Eh. Removing the frozen core gives 0.050820623775 Eh
in ORCA and 0.050791318261 Eh here, preserving a discrepancy close to
$2.93\times10^{-5}$ Eh. Alpha attachment and both ionizations provide
controls with the same orbitals and ground state.

Two additional tests probe the scope of the discrepancy.
Changing the UHF water selection from alpha to beta reproduces the
same printed 12-decimal total energies for IP and EA. For NH₂, adding
`cc-pV5Z/C` and `TrafoType trafo_ri` to the ORCA CC transformation gives
alpha and beta attachment energies of 0.174795288359 and 0.050923672321
Eh. The GPU calculation with cc-pV5Z-RI gives 0.174795287613 and
0.050894070482 Eh. The beta discrepancy persists across the two
integral treatments. This comparison uses each program's installed
fit, so small differences in the auxiliary data are possible.

Turning on `DoDyson` in the two conventional NH₂ attachment requests
reproduced the [second-order Dyson failure](M3_LOCAL_EOM.md) after
printing the energies. Both jobs stopped with a BLAS dimension error
and an MDCI error termination despite shell status zero. The archive
requires normal termination and uses `DoDyson false` throughout.

[An independent Slater–Condon program](../benchmarks/eom_charged_determinants.py)
checks the definition of the projected CCSD and EA-EOM-CCSD equations.
It needs Numba and uses explicit bit-string determinants for this small
molecule. Run it on CPU.

```bash
python -m benchmarks.eom_charged_determinants --check-ground --gradient
python -m benchmarks.eom_charged_determinants --all-electron
python -m benchmarks.eom_charged_determinants --alpha
```

The program uses the converged CC amplitudes and candidate right
vector, constructs the active Hamiltonian from one-electron integrals,
the frozen-core potential and conventional AO integrals, and evaluates
$P e^{-T} H e^T R|0\rangle$ by determinant creation and annihilation.
For EA the projected rows have at most one hole, so only terms through
three holes in $e^T R|0\rangle$ can contribute via the two-body
Hamiltonian. Ground-state singles and doubles need terms through four
holes. These cutoffs are exact for the tested projections. This checks
the actual CCSD truncation at seven active electrons.

* The ground calculation projects onto 6,293 rows from 1,024,085
  determinant coefficients. The energy error is below $7\times10^{-14}$
  Eh and the amplitude residual norm is $7.50\times10^{-11}$ Eh.
* The beta attachment calculation projects 996,475 coefficients onto
  2,110 rows. The determinant residual is $2.99\times10^{-11}$ Eh.
  An independent general spin-orbital GCCSD action and its transpose
  give residuals of $2.81\times10^{-11}$ and $2.26\times10^{-10}$ Eh.
  The alpha and all-electron beta determinant residuals are below
  $3.1\times10^{-11}$ Eh.
* The largest ORCA gradient difference occurs in the nitrogen $z$
  component. Repeating the determinant projection at all four displaced
  geometries gives −0.130435815544 Eh/Bohr. The analytic result is
  −0.130435815063. The ORCA energy derivative is −0.130417431652.
  The first two values agree to $4.81\times10^{-10}$ Eh/Bohr.

These checks support the conventional projected result and identify
a reproducible discrepancy in the tested ORCA 7.0.0 UHF MDCI beta
attachment case. The evidence does not identify a particular internal
term in ORCA. No empirical energy or gradient adjustment is applied.

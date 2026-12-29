# Analytic EOM-EE-CCSD gradients

[Roadmap G10](Electrolites_Next_Development_Plan.md) covers the total
energy derivative of an isolated valence excitation. Use `DFCCSD` for
RHF singlets or `DFUCCSD` for spin-conserving UHF and semicanonical
high-spin ROHF states. The latter also handles the $M_S=0$ sector of
a closed-shell UHF reference. HF can use exact or fitted integrals.
Correlation integrals are density fitted in all cases.
For [populations and natural orbitals](M3_EOM_POPULATION.md),
`eom_population.solve` computes the densities without nuclear derivatives.

## One geometry

```python
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom="N 0 0 0; H .03 .8 .62; H 0 -.82 .59",
            spin=1, basis="cc-pvdz")
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
mc = DFUCCSD(mf, auxbasis="cc-pv5z-ri")
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
mc.kernel()
r = mc.eomee_grad(index=0, nroots=3)
print(r.energy, r.excitation, r.gradient)
```

`electrolites.eom_grad.kernel(mc, ...)` is equivalent to
`mc.eomee_grad(...)`. The HF and CCSD calculations must have converged.
The input CC object's ground-state or triples Lambda amplitudes survive
the calculation. The result contains host data.

| Field | Meaning |
|---|---|
| `index` | Zero-based index in the current set of roots |
| `excitation` | Excitation energy $\omega$ in Eh |
| `energy` | CCSD total energy plus $\omega$ in Eh |
| `gradient` | Derivative of `energy` in Eh/Bohr, including nuclear repulsion, shape `(natm, 3)` |
| `dm1` | Relaxed total density in the full MO basis of `mc`, including frozen orbitals. Spin sum for RHF, alpha and beta matrices for DF-UCCSD |
| `density_error` | Energy reconstructed from amplitude-relaxed densities minus $E_{\rm corr}+\omega$ in Eh |
| `selection` | [Selection](M3_EOM_TRACKING.md) for a tracked root, otherwise `None` |

The default `index=0` selects the first excited state. The default
`nroots=index+2` includes one higher candidate. Set `nroots` explicitly
for a small vector space or to enlarge the search window. An energy
separation of at most 1e-9 Eh from another root in this window raises
an error. State isolation outside the computed window is the caller's
responsibility. `conv_tol=1e-12` controls Davidson energy convergence
and the residual threshold is capped at 1e-9. `z_tol=1e-9` controls
orbital response. Tighten the underlying SCF and CC tolerances when
checking derivatives.

## Following a state

For a manual scan, create `tracker = EETracker(index=0, threshold=.5)`
from `electrolites.eom_tracking` once. Call
`mc.eomee_grad(tracker=tracker, nroots=3)` on each new reference,
omitting `index`. Tracking computes the two ordered transition densities.
A failed match or gradient solve leaves the last successful reference
intact. On a failed match, inspect the spectrum and try a shorter
geometry step or a larger window. Keep atom order, laboratory frame,
basis, charge, spin, reference and frozen orbitals consistent.

The PySCF gradient scanner can also drive geomeTRIC. This example starts
at a 114 degree H–N–H angle and an N–H distance of 1.03 Å.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.geomopt import geometric_solver
from electrolites.eom_grad import Scanner

a = np.deg2rad(57)
y, z = 1.03 * np.sin(a), 1.03 * np.cos(a)
mol = gto.M(atom=[("N", (0, 0, 0)), ("H", (0, y, z)), ("H", (0, -y, z))],
            spin=1, basis="sto-3g")
mf = scf.UHF(mol)
mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
scanner = Scanner(mf, index=0, nroots=3)
ok, final = geometric_solver.kernel(scanner, maxsteps=17)
assert ok
print(final.atom_coords(unit="Angstrom"), scanner.result.energy)
```

`Scanner` accepts a PySCF or GPU4PySCF HF object and optional `frozen`
and `auxbasis` for correlation. Each call runs HF on a copy, uses the
previous HF density as an initial guess when available and solves CCSD
and EOM again. It returns the total energy and gradient. `scanner.result`
and the tracking reference advance on each successful **evaluation**,
including optimizer trial points. Inspect `scanner.converged` after an
exception. `cc_conv_tol`, `cc_conv_tol_normt` and `cc_max_cycle` on the
scanner default to 1e-11, 1e-9 and 160.

## Equations

The stationary formulation follows [Levchenko, Wang and Krylov, J.
Chem. Phys. 122, 224106 (2005), Sec. II](https://iopenshell.usc.edu/pubs/pdf/jcp-122-224106.pdf).
Write $F(T)$ for the connected CCSD amplitude residuals and
$J=\partial F/\partial T$. Choose left and right eigenvectors with
$\langle L,R\rangle=1$. The restricted singlet contraction uses
$2 L_1\cdot R_1 + L_2\cdot(2R_2-R_2^{ab\leftrightarrow ba})$.
The unrestricted contraction uses the independent packed amplitudes.
Before orbital response the Lagrangian is

$$
\mathcal L = E_{\rm HF} + E_{\rm corr}(T) + \langle Z,F(T)\rangle
 + \langle L,J R\rangle - \omega(\langle L,R\rangle - 1).
$$

The amplitude multiplier solves
$J^\dagger Z=-\partial_T E_{\rm corr}-\partial_T\langle L,J R\rangle$.
The existing Lambda solver accepts the extra source. Two details
allow the CCSD contractions to be reused.

1. For a block $B(T,L)$, take the coefficient of $u$ in
   $B(T+uR,L)-B(T+uR,0)$. The block is affine in $L$, at most quartic
   in $T$ and at most quadratic in $T$ at $L=0$. Define
   $\Delta_b(L)=B(T+bR,L)-B(T-bR,L)$. Then the desired coefficient is
   $\mathcal P B = (2\Delta_1(L)-\Delta_2(L/4))/3$. Even powers vanish.
   Scaling $L$ at $b=2$ removes both the cubic power and the linear term
   independent of $L$. This is an exact polynomial identity. The
   gradient kernel uses neither displaced geometries nor a small step.
2. For the homogeneous Lambda action, the off-solution singles block
   contains an extra contraction of $L_2$ with $F_1$. Its derivative
   along $R$ contracts $L_2$ with $(JR)_1=\omega R_1$. Subtract this
   term from the singles of $\mathcal P B$ in the corresponding spin
   metric. The CPU tests differentiate the independent right residual
   twice away from the CC solution to detect this term.

For the one- and three-index density blocks $G$, use
$G(T,Z)+\mathcal P G$. The two-electron part contracts with the fitted
three-index integrals during construction. Each of the four extra
evaluations can release its intermediates before the next. No full
four-index two-particle density is required. The ground-state gradient
code then handles frozen–active rotations, HF orbital response,
energy-weighted densities and derivatives of the three-center integrals
and Coulomb metric. ROHF uses its own spatial orbital response.

## Scope

Use real HF orbitals and isolated, spin-conserving valence states.
An occupied core can be frozen, with the lowest doubly occupied
orbitals specified by an integer on ROHF. Frozen virtuals, implicit
solvent, spin flip and CCSD(2) gradients are outside this implementation.
Separate drivers handle [isolated CVS roots](M3_CVS_GRAD.md) and
[derivative matrices for degenerate clusters](M3_EOM_DEGENERATE.md).
For ionization and attachment use the [charged-state driver](M3_EOM_CHARGED_GRAD.md).
[CVS tracking](M3_EOM_TRACKING.md) remains available independently.
The state matcher uses the transition-density score described there.
It does not reproduce an internal ORCA overlap algorithm.

## Checks against ORCA

[ORCA 7 AUTOCI §3.13.5](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
requires `NoFrozenCore` for EOM-CCSD. The [reference set](../benchmarks/data/eom_grad_orca7.json)
uses ORCA 7.0.0, cc-pVDZ, conventional HF and all electrons throughout.
Each of RHF H₂O, RHF H₂CO, UHF H₂O, doublet UHF NH₂ and triplet UHF CH₂
contributes the first two states. UHF water has opposite alpha and beta
transition densities for its first state and equal blocks for the
second. The second state reproduces the RHF singlet gradient within
1.45e-11 Eh/Bohr and its spin-summed relaxed density within 1e-8.

Maximum absolute differences for ten states, 96 nuclear derivatives and
30 **relaxed** total dipole components are given below. The dipole uses
the full relaxed density and nuclear charges. Only the correlation fit
changes between the two runs.

| CC fit | Total energy (Eh) | Excitation (Eh) | Gradient (Eh/Bohr) | Dipole (a.u.) | Wall time (s) | Sampled peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Default MP2 fit | 7.71e-4 | 6.33e-4 | 4.52e-4 | 6.87e-4 | 134.7 | 1986 |
| cc-pV5Z-RI | 2.26e-6 | 2.62e-6 | 4.67e-6 | 7.89e-6 | 135.6 | 2008 |

Each run used a single A100-SXM4-40GB and four CPU threads. Times
include interpreter startup and all ten HF, CCSD and EOM calculations.
GPU memory was sampled every 0.3 s. These small jobs do not establish
a speed ratio or a large-system memory limit. Across both runs, the
largest component of the sum of gradients was below 4e-13 Eh/Bohr and
the energy reconstruction error stayed below 7.74e-11 Eh.

For example, the first NH₂ control uses this input.

```text
! UHF cc-pVDZ AUTOCI-EOM-CCSD ExtremeSCF NoFrozenCore NoAutoStart NoSym EnGrad
%autoci
 STol = 1.0e-09
 NRoots = 3
 IRoot = 1
 EOMCC_RTol = 1.0e-9
 MaxIter = 120
end
%method
 Z_Tol = 1.0e-9
end
* xyz 0 2
N 0 0 0
H .03 .8 .62
H 0 -.82 .59
*
```

Use the coordinates, reference, charge, multiplicity (`spin + 1`),
`NRoots` and `IRoot` (`index + 1`) of each record. Set `EOMCC_RTol`
to 1e-7 for H₂CO and UHF H₂O. H₂CO needs four roots for matching left
and right solutions in these controls. For extraction, put each
`calc.inp` and `control.out` pair in a subdirectory named by the
case key. The parser requires matching left and right spectra, the
requested current root, Z-vector convergence and a relaxed AUTOCI
dipole. It reads the state-specific energy because a final energy line
can refer to the first excitation even for `IRoot = 2`.

```bash
python -m benchmarks.eom_grad --extract /path/to/controls
python -m benchmarks.eom_grad
python -m benchmarks.eom_grad --auxbasis cc-pv5z-ri
```

## Independent checks

```bash
python -m pytest -q tests/test_eom_grad.py tests/test_eom_tracking.py
python tests/test_eom_grad_gpu.py --full
python tests/test_eom_grad_gpu.py optimize closed_shell
python tests/test_eom_grad_gpu.py tiny scanner
python -m benchmarks.eom_grad_frozen --cpu
python -m benchmarks.eom_grad_frozen
```

The small STO-3G cases use the full CPU PySCF right EOM matrix.
Recompute the HF reference, CC amplitudes and excited-state energy at
each displacement. Use the four-point energy derivative with nuclear
steps of ±0.002 and ±0.004 Bohr. Perturbing the one-electron Hamiltonian
by $f z$ with $f=\pm 0.0002,\pm 0.0004$ a.u. independently checks
the contraction of the electronic density with $z$. The three cases
also check trace, symmetry, net translation, net torque, tracked and
fixed-root agreement, and preservation of cached CC multipliers.

| Reference | State (one-based) | Max difference for nine derivatives (Eh/Bohr) | Electronic moment difference (a.u.) |
|---|---:|---:|---:|
| RHF H₂O, frozen 1s | 2 | 2.00e-9 | 1.94e-10 |
| UHF NH₂, all electrons | 1 | 1.02e-10 | 6.02e-12 |
| DF-ROHF NH₂, frozen 1s | 1 | 7.12e-11 | 3.32e-11 |

For NH₂ at 104°, 108° and 104°, the matched excitation moves from
fourth to fifth and back. Omitting the fifth state at 108° rejects
the step. Retrying with five states recovers the original transition
character and yields the fixed-root gradient. The separate geomeTRIC
example converged in five evaluations to 1.03492 Å and 130.272°,
with a maximum Cartesian gradient of 1.10e-6 Eh/Bohr. The smallest
match score after initialization was 0.969. The `scanner` check uses
two geometries per reference with fitted HF and a frozen core. It
compares PySCF and GPU4PySCF orbital generation while keeping the
same GPU correlation implementation.
The maximum difference was 6.83e-13 Eh in energy and 1.06e-9
Eh/Bohr in the gradient. H₂/STO-3G checks both one and two roots
in a two-dimensional singlet space. Its H z gradient differs from
the PySCF derivative by 2.42e-12 Eh/Bohr or less.

### Frozen-core diagnostic

In a separate unsupported ORCA 7.0.0 frozen-core trial on water, the
printed O z gradient for the second RHF excitation was −0.083842011
Eh/Bohr. Differentiating ORCA's own displaced energies for the same
state gave +0.13915504 Eh/Bohr. Normal termination alone cannot
validate this setting. The ORCA reference set excludes these runs.

[The frozen-core benchmark](../benchmarks/eom_grad_frozen.py) takes
the four open-shell or RHF geometries from the reference set, freezes
each C, N or O 1s and compares the second state's first-atom z derivative
to independent [PySCF energies](../benchmarks/data/eom_grad_frozen_pyscf.json).
Both computations use cc-pV5Z-RI for correlation. The `--cpu` command
regenerates energies in displacement order −0.004, −0.002, +0.002,
+0.004 Bohr. The CPU Davidson residual norms must be below 2e-9.
The GPU command uses the saved energies and checks the analytic
derivative and energy reconstruction. This separate comparison covers
one component per molecule. The largest difference was 1.21e-10
Eh/Bohr or less. Regenerating all 16 displaced total energies with
three CPU threads instead of two changed them by at most 3.0e-13 Eh.

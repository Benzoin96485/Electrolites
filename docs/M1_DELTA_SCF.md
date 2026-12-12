# M1-6: MOM/IMOM ΔSCF and state tracking

This is item 6 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering row G17.
The `delta_scf` feature runs non-aufbau SCF solutions on GPU4PySCF mean
fields, starting from user-specified occupations. The occupations are kept
by the maximum overlap method: IMOM (default) uses a fixed reference, MOM
uses the previous iteration.

```python
import electrolites
electrolites.enable('delta_scf')
from electrolites import delta_scf as D

res = D.excite(mf, [('b', 'HOMO-4', 'LUMO')])   # UHF/UKS; spin a/b, labels or indices
res['omega_ev'], res['overlap_ground'], res['margin'], res['s2']
g = res['mf'].nuc_grad_method().kernel()        # the SCF gradient on that occupation
s = D.singlet(mf_rks, 'HOMO', 'LUMO')           # spin-purified open-shell singlet
r2 = D.track(res, mf_at_new_geometry)           # follow the state
```

| function | what it does |
|---|---|
| `excite(mf, excitations, ionize, method='imom', metric='projection', level_shift=0)` | Moves electrons in a converged ground state (UHF/UKS `(spin, i, a)`, RHF/RKS `(i, a)` moves a pair) and/or removes them (`ionize=[(spin, i)]`). It then runs the SCF with MOM/IMOM occupations and returns the state, its diagnostics and the converged mean field. |
| `singlet(mf, i, a)` | Ziegler–Rauk–Baerends purification: `E_S = 2E(M_s=0 mixed) − E(triplet)`. The triplet is the `M_s = 1` determinant `i_β → a_α`, run from the same orbitals. |
| `track(res_prev, mf_new)` | Projects the previous excited orbitals onto a new geometry, uses them as both the guess and the IMOM reference, and reports the determinant overlap with the previous point. |
| `mom(mf, mo_ref, occ_ref, method, metric)` | Installs the MOM/IMOM `get_occ` on any UHF/UKS/RHF/RKS object. |
| `excited_occupation`, `orbital_index`, `determinant_overlap`, `project_orbitals`, `unrestricted` | Helpers. `unrestricted` replaces GPU4PySCF's `to_uhf`/`to_uks`, which are `NotImplemented` in 1.8.1. |

Every result reports:

- `omega` (Eh and eV, relative to the ground state);
- `overlap_initial`, the determinant overlap with the starting
  determinant;
- `overlap_ground`, the overlap with the ground state;
- `collapsed`, set when `|ω| < 1e-5` or `overlap_ground > 0.9`;
- `aufbau`, whether the final occupation is simply the aufbau one;
- `margin`, the smallest selected overlap score minus the largest rejected
  one in the last cycle (near 0 means the selection is ambiguous);
- `s2` and `cycles`.

## Validation

Run with `python tests/test_delta_scf.py` on an A100-80GB. Every case uses
def2-SVP. The host reference is PySCF's `scf.addons.mom_occ`, which is IMOM
with the projection metric, started from the same orbitals and occupation.

Against PySCF IMOM on the host (same occupation reached in every case):

| system | reference | excitation | ω (eV) | E − E_PySCF (Eh) | ⟨g\|x⟩ | margin | ⟨S²⟩ | GPU / host (s) |
|---|---|---|---|---|---|---|---|---|
| water | UHF | α HOMO → LUMO | 7.1069 | +1.3e-12 | 7.7e-16 | 0.973 | 1.0095 | 5.3 / 0.0 |
| water | UKS-B3LYP | α HOMO → LUMO | 7.7062 | −4.0e-13 | 1.2e-16 | 0.978 | 1.0032 | 5.3 / 0.2 |
| formaldehyde | RHF | n² → π*² (double) | 11.1536 | +7.4e-13 | 6.5e-18 | 0.981 | – | 5.3 / 0.0 |
| alanine dipeptide | UKS-B3LYP | α HOMO → LUMO | 7.4437 | +3.0e-10 | 6.3e-3 | 0.273 | 1.0063 | 54.8 / 53.6–107 |
| CuCl2 (S = 1/2, open-shell TM) | UHF | β HOMO−4 (Cl σ) → LUMO (Cu 3d hole) | 3.9127 | +1.7e-10 | 2.7e-3 | 0.086 | 0.8073 | 84 / 0.2 |

The small molecules finish in a few seconds of fixed set-up on the GPU, so
the host is faster there.

For alanine dipeptide (B3LYP), one Fock build takes 0.44 s on the GPU and
1.85 s on the host (4.2×). The GPU ΔSCF still takes about the same wall
time, because it runs 109 cycles against 53 on the host. It reaches
|g| = 1.4e-7 by cycle 49. It then drifts: |g| rises to 7e-7 and the energy
climbs by 4e-10 Eh, until DIIS drops to |g| = 1e-9 at cycle 109. The cause
of this stall is not identified yet. It is an open item, because the
per-cycle speed-up is there. The host time varies between runs on the
shared node (53.6 s and 107 s).

For CuCl2, both codes stop at an orbital-gradient floor of about 3e-7.
PySCF does not reach 1e-7 either: it reports `converged=False` after 200
cycles, with the energy unchanged to 2e-11 Eh. The CuCl2 comparison
therefore uses `conv_tol_grad = 1e-6` on both sides. The ΔSCF itself takes
33 unshifted cycles. The test's ground-state CuCl2 SCF stalls at the same
floor and is finished with a 0.25 Eh level shift followed by an unshifted
run.

Against ORCA 6.1.1 `DeltaSCF` (UHF, same geometry and basis, `VeryTightSCF`):

| system | ORCA input | E_ground and E_exc vs ORCA (Eh) | ω here / ORCA (eV) |
|---|---|---|---|
| water | `AlphaConf 0,1` | +1.5e-9 | 7.10686 / 7.10686 |
| CuCl2 | `BetaConf 0,1,1,1,1,1` (HOMO−4 → LUMO) | +5.1e-9 | 3.91270 / 3.91270 |

ORCA's ⟨S²⟩ for the CuCl2 state is 0.807338, against 0.8073 here.

Other checks:

- **MOM vs IMOM.** Formaldehyde n → π* gives 3.5158 eV with both. Without
  MOM the same guess falls back to the ground state (E − E_ground =
  −5.7e-13), and `collapsed` is set on that solution (⟨g|x⟩ = 1.0000).
- **Spin purification (water, B3LYP).** ⟨S²⟩ is 1.0032 for the mixed
  determinant and 2.0016 for the triplet. ω_S = 7.9381 eV,
  ω_mixed = 7.7062 eV and ω_T = 7.4744 eV, with E_S = 2E_mixed − E_T. The
  ΔSCF triplet equals the aufbau M_S = 1 ground state to 2.4e-13 Eh.
- **Gradient.** The analytic gradient of the water UHF ΔSCF state matches
  a central difference to 2.9e-7 Eh/bohr (0.36 s).
- **Tracking.** Along a five-point C=O stretch of formaldehyde,
  `delta_scf.track` follows n → π* without collapse: ω = 3.516, 3.238,
  2.966, 2.698, 2.438 eV, max |Δ²ω| 0.006 eV. The smallest neighbour
  overlap is 0.881. That is 0.999 of the ground state's own neighbour
  overlap, so the loss comes from the geometry change, not from the state.


## Ill-posed cases: degenerate donors and acceptors

MOM keeps an occupied *space*. If the excitation removes an electron from
one partner of a degenerate pair, or puts it into one, the SCF can rotate
the pair freely. The projection scores of the two partners then tie
(`margin` → 0), and the iterations wander. Two cases show this:

- **CuCl2 β HOMO → LUMO.** The β HOMO is one of a Cl π pair split by
  4e-6 Eh in the 178.7° geometry. Neither PySCF on the host nor this code
  converges in 60 cycles, with or without a 0.3 Eh level shift. ORCA 6.1.1
  `DeltaSCF` (`BetaConf 0,1`) does not converge in 124 cycles.
- **FeCl4⁻ β HOMO → LUMO (Td, t1 → e).** IMOM with DIIS oscillates here.
  ORCA 6.1.1 oscillates too and collapses to the ground state. With a 0.3
  Eh level shift, this code and PySCF end 0.025 Eh apart after 200 cycles.

Such states need a symmetry-broken starting orbital (choose a real
combination of the pair yourself) or an ensemble or state-averaged method.
The test therefore uses the non-degenerate Cl σ donor (β HOMO−4) for
CuCl2.

## Limits

- ROHF/ROKS references are refused. Use UHF/UKS; a closed-shell RHF/RKS
  ground state is converted automatically for spin-flipping moves.
- Solvent models are refused, because the non-equilibrium solvation of an
  excited state is not defined here.
- There is no automatic state search, no NOCI transition densities or
  dipoles, and no generalised Mulliken–Hush couplings. These follow-ups are
  listed in the plan.
- The gradient is that of the SCF energy on the converged non-aufbau
  occupation, which is exact for a stationary ΔSCF solution. Spin-purified
  singlet gradients combine two of them (`2∇E_mixed − ∇E_T`) and are left to
  the caller.

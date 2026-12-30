# Following a DF-EOM-SF-CCSD root across geometries (G10)

`electrolites.ueom_sf_tracking.SFTracker` follows one isolated spin-flip
transition of a real UHF or high-spin ROHF reference. It compares both
ordered one-body transition densities in the changing atomic-orbital
basis. The first accepted root determines the polarization $\Delta M_s$.
The selected energy index can change at later geometries.
The [gradient scanner](M3_UEOM_SF_SCANNER.md) passes the selected pair
to the [analytic derivative](M3_UEOM_SF_GRAD.md) before committing
the reference for the next geometry.

The [ORCA 7 AUTOCI manual, §3.13.5.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#excited-state-geometry-optimization)
describes tracking EOM-CCSD roots using both transition directions,
a default acceptance threshold of 0.5 and retention of the last reference
after a weak match. Here we extend the
[Electrolites EE score](M3_EOM_TRACKING.md) to off-diagonal spin blocks.
The polarization filter, normalization and tie rules below specify
this implementation. Equivalence to an internal ORCA spin-flip procedure
has not been established.

## Example with real energy reordering

This scan bends triplet methylene in the $yz$ plane, with both C–H
distances fixed at 1.10 Å. Orbital 0 of each spin is frozen. The
lowest six lowering roots include the $M_s=0$ triplet partner.
The tracked root follows the zero-based indices 3, 4, 3.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites import ueom_sf_density as sf
from electrolites.ueom_sf_tracking import SFTracker

tracker = SFTracker(index=3, threshold=.5)
for degrees in (94, 102, 94):
    angle = np.deg2rad(degrees / 2)
    y, z = 1.10 * np.sin(angle), 1.10 * np.cos(angle)
    atom = [('C', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]
    mol = gto.M(atom=atom, spin=2, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    cc = DFUCCSD(mf.to_gpu(), frozen=1)
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1.e-12, 1.e-10, 160
    cc.kernel()
    d = sf.kernel(cc, nroots=6, delta_ms=-1)
    state = tracker.update(cc, d)
    if not state.accepted:
        raise RuntimeError('inspect the step and root window')
    print(degrees, state.index, d.pairs.energies[state.index], state.scores)
```

`update(cc, d)` accepts [SpinFlipDensities](M3_UEOM_SF_DENSITY.md)
from `sf.kernel` or `sf.from_pairs`. Alternatively pass
`tracker.update(cc, pairs)` with [SpinFlipPairs](M3_UEOM_SF_LEFT.md)
from `cc.eomsf_pairs`. This second route uses `sf.from_pairs`, which
checks both eigenrelations at the current geometry and solves for
CCSD Lambda if necessary. Supplying precomputed densities saves these
operations. The tracker checks the active coefficients, AO metric,
spin labels and recorded residuals. Keep the densities and paired
vectors from the same converged CC calculation. Changes to amplitudes
or a translation of the whole molecule can leave the basis checks
unchanged.

The return value is the same `Selection` used by `EETracker`.
Always check `accepted` before indexing the current spectrum.
`index` is zero-based in the supplied order, including when both
polarizations are present. On the first call `scores` is `None`.
Afterwards it has one entry per candidate, including any extra
partners returned by the eigensolver at the edge of the root window.

### Defer updating the reference

A subsequent calculation can fail after a root is chosen.
`trial` commits the new reference on a normal exit with an accepted
selection. An exception escaping the block preserves the saved state.
For example, pass a callback that raises if it fails to converge.

```python
def tracked_step(tracker, cc, d, evaluate):
    with tracker.trial(cc, d) as choice:
        if not choice.accepted:
            raise RuntimeError('no unambiguous spin-flip root')
        return evaluate(cc, d.pairs, choice.index)
```

## Transition overlap

For the ordered spin-orbital matrix elements, see
[Tsuru et al., Eq. (20)](https://doi.org/10.1063/1.5115154)
and [Andersen et al., Eqs. (20)–(21)](https://doi.org/10.1021/acs.jctc.1c00937).
We store the annihilation index first,
$D_{ij}[p,q]=\langle\Psi_i^L|a_q^\dagger a_p|\Psi_j^R\rangle$.
The spin-changing operators are the $M=\pm 1$ components in
[Pokhilko and Krylov, Eqs. (10)–(13)](https://doi.org/10.1021/acs.jpclett.9b02120).
A spin-free electric dipole cannot probe the reference-to-SF
transition. Its spin-changing transition density can still carry
state character.

| $\Delta M_s$ | Donor $h$ | Acceptor $p$ | `dm_0k[k]` rows, columns | `dm_k0[k]` rows, columns |
| ---: | --- | --- | --- | --- |
| −1 | alpha | beta | beta, alpha | alpha, beta |
| +1 | beta | alpha | alpha, beta | beta, alpha |

For each spin $s$, form the overlap between the new and old active
orthonormal MOs. PySCF evaluates the actual two-geometry AO integrals.

```math
B_s=(C_s^{\rm new})^T S_{\rm AO}^{\rm new,old} C_s^{\rm old}.
```

Write $F=D_{0k}/\|D_{0k}\|_F$ and $R=D_{k0}/\|D_{k0}\|_F$.
Normalize each matrix **before** projecting between geometries.
The matrices can be rectangular. For a candidate in the original
polarization use the Frobenius inner product $\langle A,B\rangle_F$
and compute

```math
a_k=\langle F_k^{\rm new}, B_p F^{\rm old} B_h^T\rangle_F,\qquad
b_k=\langle R_k^{\rm new}, B_h R^{\rm old} B_p^T\rangle_F,\qquad
q_k=\sqrt{\operatorname{clip}(a_k b_k,0,1)} .
```

The two directions are independent in a non-Hermitian calculation.
Simultaneous sign changes and reciprocal real rescaling of the right
and left eigenvectors leave $q_k$ unchanged. A single reversed sign
between directions suppresses a match. The two MO projections account
for arbitrary orbital rotations and permutations. The score measures
transition character. It is not a many-electron wavefunction overlap,
a probability, a total-spin assignment or an oscillator strength.

## Ambiguities and limits

- Supply a window containing the previous index and the state of
  interest. Use extra roots around crossings. Opposite polarizations
  never compete and score zero, even for equal energies.
- Within the selected polarization, a root must be isolated both in
  `pairs.groups` and within $10^{-9}$ hartree. This respects an
  enlarged `degeneracy_tol` supplied to the solver. A same-sector
  multiple root has no unique individual transition under changes
  of basis inside the degenerate space. Select an isolated root or
  analyze the full manifold separately.
- A vanishing direction scores zero. A vanishing or unresolved
  initial transition raises an error. Later, a maximum below the
  threshold, a tie within $10^{-10}$, a missing polarization or an
  unresolved winner returns `accepted=False` and the **previous**
  index. The saved molecule, orbitals and densities remain unchanged.
  Reduce the step or enlarge the window before retrying. Scores within
  $10^{-13}$ of one round to unity.
- Keep the same atoms, ordering, charge, spin, reference type and
  laboratory frame. There is no rigid alignment. Preserving a
  physically consistent active space and SCF branch is essential.
  A change in one-body character, spin contamination or a transition
  dominated by doubles can make the assignment unreliable. The
  procedure follows character locally and does not impose a global
  one-to-one assignment across several tracked roots.

## Reproduction

```sh
python -m benchmarks.ueom_sf_tracking --cpu-only
python -m benchmarks.ueom_sf_tracking
python -m pytest -q tests/test_ueom_sf_tracking*.py
```

The [benchmark](../benchmarks/ueom_sf_tracking.py) builds the complete
12-dimensional PySCF SF Jacobian for HeH⁺/6-31G on the CPU and solves
each polarization with dense linear algebra. An independent two-electron
full CI uses the same fitted two-body interaction and the same reference
Fock matrix. A creation and an annihilation operator between CI
determinants give the spin-changing transitions. A direct four-index
AO contraction evaluates all 72 within-sector scores between 0.78 and
0.94 Å, including the full bra and ket metrics. All 72 opposite-sector
scores must vanish. The GPU benchmark repeats this comparison with
the actual paired eigensolver and both ordered densities.

For CH₂ and NH₂, an independent check uses the two mirror planes of
the bent molecules. Reflection of $x$ reverses the central $p_x$
orbital. Reflection of $y$ reverses $p_y$ and exchanges the two
hydrogens. The two ordered AO matrices must have the same pair of
reflection signs. At an interchange the signs move to a different
energy index. The benchmark also projects all roots with the four-index
AO contraction and follows both branches back to the original geometry
using the cached paired roots.

### Results

PySCF 2.13.0, GPU4PySCF 1.8.1 and CuPy 14.0.1 were used on an
A100-SXM4-40GB. Maximum absolute errors against the HeH⁺ full CI were

| Paired calculation | SF energy (Eh) | Allowed score | Opposite-sector score |
| --- | ---: | ---: | ---: |
| Dense PySCF Jacobian on CPU | 5.98e−12 | 1.52e−10 | 0 |
| DF-EOM-SF-CCSD on GPU | 6.03e−12 | 1.52e−10 | 0 |

Both bending scans used STO-3G with the central 1s frozen. The triplet
CH₂ calculation used six lowering roots at 94° and 102°. The doublet
NH₂ calculation used five raising roots at 92° and 102°, with N–H
distances of 1.03 Å. The two score columns show the outgoing overlap.
The paths include the return to the first geometry. Signs are the
transition parities under the $x$ and $y$ reflections, respectively.

| System | $\Delta M_s$ | Index path | Signs | UHF | High-spin ROHF |
| --- | ---: | --- | --- | ---: | ---: |
| CH₂ | −1 | 3 → 4 → 3 | +, − | 0.997211 | 0.997192 |
| CH₂ | −1 | 4 → 3 → 4 | −, + | 0.999052 | 0.999049 |
| NH₂ | +1 | 0 → 1 → 0 | +, − | 0.990430 | 0.990433 |
| NH₂ | +1 | 1 → 0 → 1 | +, + | 0.980979 | 0.980975 |

The maximum difference between MO and AO scores over all candidates
and both directions of travel was below $4\times10^{-15}$. The tests
also check independent orbital rotations, unequal spin dimensions,
reciprocal scales from $10^{-220}$ to $10^{220}$, missing or
sign-inconsistent directions, mixed-spin degeneracies, ambiguous
same-spin roots, stale pairs and retries after a failed downstream
calculation.

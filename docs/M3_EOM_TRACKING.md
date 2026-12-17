# Tracking EOM-EE-CCSD states across geometries

[Roadmap G10](Electrolites_Next_Development_Plan.md) starts with a
tracker for one isolated neutral excitation. It takes ordered transition
densities at successive geometries. The eigensolver and density
contractions run on the GPU. The tracker uses the PySCF cross-geometry
AO overlap and small host matrix products.

| Reference | Valence calculation with ordered densities |
|---|---|
| RHF singlets, conventional CCSD or DFCCSD | `_, p = eom_gpu.eomee_singlet_properties(mc, nroots=5, with_density=True)` |
| UHF or high-spin ROHF, spin-conserving DFUCCSD | `p = mc.eomee_properties(5, with_density=True)` |

For a selected core use
`_, p = cvs.absorption(mc, core=0, nroots=3, with_density=True)`
on either reference. The chosen core must stay active and represent the
same physical hole throughout the scan. See [CVS](M3_CVS.md).

## Example

Follow the fourth excitation of NH₂ through an interchange of the
fourth and fifth roots. Indices in the Python interface start at zero.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.dfuccsd import DFUCCSD
from electrolites.eom_tracking import EETracker

tracker = EETracker(index=3, threshold=.5)
for angle in (104, 108, 104):
    y = 1.03 * np.sin(np.deg2rad(angle / 2))
    z = 1.03 * np.cos(np.deg2rad(angle / 2))
    mol = gto.M(atom=[("N", (0, 0, 0)), ("H", (0, y, z)), ("H", (0, -y, z))],
                basis="sto-3g", spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = DFUCCSD(mf.to_gpu())
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    p = mc.eomee_properties(5, with_density=True)
    state = tracker.update(mc, p)
    if not state.accepted:
        raise RuntimeError("Check the root window and geometry step")
    print(angle, state.index, p["e"][state.index], state.scores)
```

The indices are 3, 4, 3 and the energies are approximately 0.50574231,
0.50764694 and 0.50574231 Eh. The first selection stores the requested
state and returns `scores=None`. For each later step `scores` follows the
current root order. When a match fails, `accepted=False` and `index`
retains the previous index. The saved geometry, orbitals and both
densities remain unchanged. Retry the same geometry with more roots or
take a smaller step. Check `accepted` before using any returned index.

## Definition and limits

The [ORCA 7 AUTOCI manual, §3.13.5.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
describes following both transition directions and retaining the last
reference below a threshold of 0.5. The following normalization,
combination and tie rules specify the Electrolites implementation.
Numerical equivalence to an internal ORCA overlap formula is untested.

For each spin use active MO coefficients and form
$S=C_{\rm new}^T S_{\rm AO}^{\rm new,old} C_{\rm old}$. In each
transition direction normalize the two spin blocks together to unit
Frobenius norm. For a candidate $k$, compute

$$
s_{d,k}=\sum_{\sigma=\alpha,\beta}
\operatorname{Tr}[(D_{d,k,\sigma}^{\rm new})^T
S_\sigma D_{d,\sigma}^{\rm old} S_\sigma^T],\qquad
q_k=\sqrt{\max(0,s_{0k,k}\,s_{k0,k})}.
$$

Here $d$ denotes the forward or reverse transition. The two
directions must agree in sign. Simultaneous phase changes cancel,
as do reciprocal rescalings of the left and right vectors. The use
of both MO indices makes the score invariant to rotations or
permutations of the active orbital representation. It measures
one-body transition character. Higher excitations with negligible
one-body character can be difficult to track.

The tracker takes the largest score at or above the threshold. A
vanishing direction scores zero. Ties within 1e-10 and energy
degeneracies within 1e-9 Eh of the selected candidate are rejected.
A degenerate or vanishing initial transition raises an error. The
search window must include the previous index. Keep the same atom
order, charge, spin, reference, sector and laboratory frame. Rigid
realignment and tracking a whole degenerate subspace are outside this
interface. For a valence state the [analytic gradient](M3_EOM_GRAD.md)
can select a root with this tracker. It updates the reference only after
the response equations and the gradient evaluation succeed.

The [open-shell convention](M3_UEOM_PROPERTIES.md) applies to both
references. Each of `dm_0k` and `dm_k0` contains a pair of active
spin matrices, with the root index first. For singlets the two
spin matrices are identical. The ordered RHF path uses the raw
one-body blocks before symmetrization, matches eigenvectors in the
singlet metric and recomputes CCSD Λ. The default singlet solver
uses a tolerance of 1e-12 or tighter for these densities. An explicit
solver object retains its own settings. The original dipole-only
interface remains available.

## Checks

```sh
python -m pytest -q tests/test_eom_tracking.py
python tests/test_eom_tracking_gpu.py
python tests/test_eom_tracking_rhf_gpu.py
```

* Independent four-index AO contractions check the two MO projections.
  CPU tests rotate each spin space, change root order, phase and
  normalization, and use different frozen masks. Ambiguous, zero and
  sign-inconsistent transitions leave the saved state intact.
* The UHF NH₂ scan above identifies the two roots independently by
  exchanging the H atoms and reversing the N 2py orbital. Both ordered
  densities give the same reflection parity. The odd state moves
  from fourth to fifth (score 0.998369) and the even state from fifth
  to fourth (0.998305). The reverse scan recovers both. Removing the
  fifth root from the second geometry produces a rejection. Retrying
  with all five succeeds.
* RHF LiH/STO-3G valence and Li 1s CVS scores are 0.999852 and
  0.999991 after changing the H z coordinate by 0.025 Å. These four
  roots and three valence singlets of distorted H₄ give both ordered
  densities within 5.56e-16 of explicit determinant-space matrix
  elements on an A100. Dipoles and strengths agree with the original
  symmetric-operator contraction to 1e-11.

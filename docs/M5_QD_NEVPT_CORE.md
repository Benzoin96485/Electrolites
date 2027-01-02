# State-specific frozen orbitals in SC and FIC NEVPT2

`FICNEVPT2` and `QDNEVPT2` now accept `core_orbitals='state'`.
The default `'fixed'` retains the first `nfrozen` input orbitals as
the frozen subspace. The choice concerns partially frozen **inactive**
orbitals. It leaves active orbital membership and the number of
frozen electron pairs unchanged.

```python
from benchmarks.qd_nevpt_bloch import archived, reference
from electrolites.mrpt2_multistate import QDNEVPT2

mc = reference('water-fc', archived('water-fc'))
pt = QDNEVPT2(mc, backend='cpu', nfrozen=1, core_orbitals='state',
              contraction='sc', h_class='store')
pt.kernel()
print(pt.e_single, pt.bloch().e_tot, pt.e_tot)
print([p.frozen_gap for p in pt.pts])
tr = pt.pts[0].transition(pt.pts[1], kind='sc')
print(tr.overlap, tr.dipole())
```

`tr` here describes the two corrected single states before QD mixing.
After QD mixing, use [state densities](M5_QD_NEVPT_TRANSITIONS.md).
Each single-state object supplies both `e_tot_sc` and `e_tot` (FIC).
A separate solve can use `FICNEVPT2(mc, root=1, nfrozen=1,
backend='cpu', core_orbitals='state')`.

## Definition

For each root $J$, form
$F_J=h+J[D_J]-K[D_J]/2$ with $D_J$ containing all inactive pairs
and the active one-particle density. Use the same exact or RI
integrals as the correlation step. With $0<f<n_c$ for `nfrozen`
$f$ and total inactive count $n_c$, diagonalize the full inactive
block of $F_J$. Freeze its $f$ lowest eigenvectors, rebuild the
one-electron Hamiltonian dressed by those pairs and transform the
two-electron integrals over the remaining orbitals. Both SC and FIC
use this partition.

The sorted eigenvalue gap $\epsilon_{f+1}-\epsilon_f$ in Eh is
`frozen_gap`. A gap at or below $10^{-5}$ Eh raises `ValueError`
because the canonicalization can rotate orbitals in a cluster this
close. Use a specified input projector for such a boundary.
`frozen_gap` is `None` for `'fixed'` or when there is no split.
State selection requires full CAS vectors and the state's own Fock
density. DMRG, selected CI, a supplied `fock_dm_ao` and analytic
derivatives of this selection are outside this implementation.

### Two projections

The [Bloch column](M5_QD_NEVPT_BLOCH.md#equation-audit)
$B_{IJ}=\langle I|H|1_J\rangle$ uses the ket's orbitals throughout.
Every CAS reference occupies the entire inactive space twice.
Rotating it by an orthogonal $U_J$ contributes
$\det(U_J)^2=1$ to **each** bra. Its active vector is rotated to the
ket's active axes. The frozen-energy constant multiplies
$\langle I|1_J\rangle=0$ for all $I,J$. Hence neither a change
to the reduced-space metric nor an overlap of two corrections enters
this Hamiltonian. The arithmetic symmetrization is unchanged.

The [transition](M5_MRPT2_TRANSITIONS.md) above *does* involve
$\langle1_I|1_J\rangle$. It restores the frozen pairs and transforms
the normalized truncated states into a common all-electron frame
before evaluating the overlap and all spin blocks. It needs stored
H-class amplitudes. The SOC state-interaction driver still requires
a common frozen subspace and rejects distinct projectors.

## Evidence for the convention

[Angeli et al. (2004)](https://doi.org/10.1063/1.1778711),
equations (15)–(18), define the column-wise perturbation.
The [ORCA 7 manual, §3.18.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
specifies separate canonicalization for each root in QD-NEVPT2.
The order of canonicalization and freezing here follows a numerical
control. It is an inference for the tested inputs.

The fixed-orbital replay uses the same [archived ORCA 7.0.0
SC-NEVPT2 runs](../benchmarks/data/qd_nevpt_bloch_orca7.json)
for both choices. All cases use STO-3G, one frozen pair and exact
integrals. Entries are maximum absolute differences in Eh. The
fixed column gives the larger of the two QD spectral errors. The
last column gives the largest sine of a principal angle across
selected frozen spaces, $\max_{IJ}\|P_I-P_J\|_2$.

| System | Fixed | State single | State Bloch | State symmetric | Max sine |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₂ (2,2), two roots | 1.36e−7 | 5.26e−11 | 5.26e−11 | 5.26e−11 | 9.09e−5 |
| CH₂ (4,4), three roots | 3.03e−7 | 4.83e−11 | 4.82e−11 | 4.82e−11 | 1.54e−4 |
| H₂O (4,3), three roots | 4.53e−7 | 1.01e−10 | 1.01e−10 | 1.01e−10 | 9.31e−4 |

All state-selected matrices agree within half a unit of the last
printed decimal (six places), after one sign per reference on both
axes. The single-state discrepancies already explain the observed
scale of the spectral differences. These tests give no evidence of
an ORCA diagonalization error. FIC and RI were checked separately
against determinants.

## Independent all-electron tests

```sh
python -m benchmarks.qd_nevpt_core
python -m benchmarks.qd_nevpt_core --fit
python -m pytest -q tests/test_qd_nevpt_core.py
```

The [benchmark](../benchmarks/qd_nevpt_core.py) starts from
all-electron determinant densities. It selects the core separately,
solves SC by external occupation sectors or FIC by explicit excitation
images and embeds the frozen pairs by occupation bit masks. Each
wavefunction is then rotated back to the **original** orbitals.
It projects the unnormalized corrections on all $H|I\rangle$
and evaluates the normalized one-body matrices independently with
PySCF transition densities.

Over 12 CPU cases (three systems, SC and FIC, exact and Weigend
RI), the maximum $|\langle I|1_J\rangle|$ was below 4.74e−16.
The largest discrepancies in the Bloch matrix and the two QD
spectra were 2.85e−14 and 8.53e−14 Eh. For normalized states the
overlap, spin blocks and dipole agreed to 5.55e−12, 5.81e−12 and
3.20e−12 e bohr respectively. Tests also include two frozen pairs,
reordered roots with changed signs, rotations across the input
freeze boundary, and stored and streamed H classes on CPU and GPU.

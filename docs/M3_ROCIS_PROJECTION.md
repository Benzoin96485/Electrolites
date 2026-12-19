# Separating core PNO truncation and DFT/ROCIS rebuilding

[Core PNO selection](M3_ROCIS_PNO.md) changes the virtual orbitals.
[DFT/ROCIS](M3_ROCIS_DFT.md) scales diagonal and off-diagonal terms
differently. Rebuilding the model on the new orbitals can therefore move
a peak even if the virtual dimension stays constant.

* The default `CorePNO` calculation rebuilds the Hamiltonian on the
  rotated virtuals. This reproduces the shifts observed with ORCA 7.0.0.
* Use `project_dft=True` to keep the DFT/ROCIS operator of the input
  orbitals and solve its restriction to the chosen subspace. This option
  works for $S$, $S+1$ and [contracted $S-1$](M3_ROCIS_LOWER.md),
  including [SOC](M3_ROCIS_SOC.md) and
  [RIXS](M3_ROCIS_RIXS.md). It preserves the parent spectrum at full rank.
  The parent model itself still depends on the input orbital convention.
* Use `rocis_convergence.analyze` on small windows to measure both effects.
  High-spin ROHF already gives the projected Hamiltonian under a common
  virtual rotation. It needs no correction and rejects `project_dft=True`.

## NH₂ nitrogen K edge

```python
import numpy as np
from pyscf import dft, gto
from pyscf.data.nist import HARTREE2EV
from electrolites import rocis, rocis_convergence

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            spin=1, basis='def2-svp', verbose=0)
mf = dft.ROKS(mol, xc='B3LYP5')
mf.grids.level = 4
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
opt = dict(dftcis='default', orbwin=(0, 0, 0, -1))
pno = rocis.CorePNO(atoms=(0,), cutoff=1.e-11, project_dft=True)
compact = rocis.analyze(mf, 8, higher=4, pno=pno, **opt)

audit = rocis_convergence.analyze(mf, 8, pno=rocis.CorePNO(atoms=(0,)),
                                  cutoffs=[0., 1.e-11, 1.e-7], **opt)
for p in audit['points']:
    print(p['pno']['retained'], HARTREE2EV*p['truncation'][4],
          HARTREE2EV*p['rebuilding'][4], p['retained_weight'][5],
          p['rebuilt_overlap'][5, 5])
np.testing.assert_allclose(compact['energy'], audit['points'][1]['projected']['energy'],
                           atol=1.e-10, rtol=0.)
```

The fifth excited doublet in this example illustrates the distinction.
The last column uses the full fifth root and the rebuilt fifth root.

| Virtual rank | Truncation (eV) | Rebuilding (eV) | Weight kept | Squared overlap |
|---:|---:|---:|---:|---:|
| 19 | 0.000000 | 0.321113 | 1.0000 | 0.9942 |
| 11 | 7.578189 | 0.924377 | 0.5909 | 0.5680 |
| 4 | 16.227646 | 0.007161 | 0.2290 | <1e-12 |

At rank 11 the first gap changes by just 0.00346 eV. At rank 4 the
small rebuilding term for the fifth gap hides the complete loss of
overlap between the two fifth roots. Compare the states and strengths
throughout the band of interest before choosing a cutoff.

## Retaining low virtual orbitals

At a fixed cutoff one can add selected input virtuals to the PNO
space and project the parent model onto that enlarged space. For the
four B3LYP/def2-TZVP controls below, the extra columns are the first
12 virtuals in SCF order. The three error columns give the maximum
absolute change in the first eight ordered reference-spin gaps from
the uncompressed calculation in eV. The cutoff is $10^{-11}$.

| System | PNO rank | Combined / full | Project PNOs | Rebuild combined | Project combined |
|---|---:|---:|---:|---:|---:|
| CH₂ | 22 | 34 / 38 | 6.3512 | 0.4109 | 0.00109 |
| NH₂ | 21 | 33 / 38 | 9.5115 | 0.4221 | 0.02097 |
| HCO | 42 | 54 / 60 | 7.2476 | 0.6246 | 0.00537 |
| PH₂ | 35 | 40 / 40 | 3.1590 | 0.2891 | <1e-10 |

The PH₂ calculation recovers the entire virtual space. It gains
no compression. The appropriate number of extra virtuals depends on the
system. Check the desired roots, overlaps and intensities in each case.

```python
from dataclasses import replace
import json
import numpy as np
from benchmarks.rocis_pno import DATA, options, reference, solve
from electrolites import rocis

cases = json.loads(DATA.read_text())
for name in ('ch2', 'nh2', 'hco', 'ph2'):
    row = cases[f'basis1/{name}-b3-11']
    mf = solve(reference(row['input']))
    opts = options(row)
    sel = opts.pop('pno')
    extra = np.flatnonzero(mf.mo_occ == 0)[:12]
    full = rocis.analyze(mf, 8, **opts)
    for added, project in [((), True), (extra, False), (extra, True)]:
        pno = replace(sel, include_virtual=added, project_dft=project)
        r = rocis.analyze(mf, 8, pno=pno, **opts)
        print(name, r['pno']['retained'], max(abs(r['energy_ev']-full['energy_ev'])))
```

## Reading the diagnostic

The `reference` uses the full input virtual window. Each entry in
`points` reports the PNO selection, a direct projection (`projected`)
and the actual compact calculation (`rebuilt`). Every solution includes
the CI ground shift relative to the reference determinant, the weight of
that determinant in the ground state, ordered excitation gaps (`energy`)
in Hartree and length-gauge oscillator strengths (`f_length`).
`nroots` counts excited states. It must fit every reduced space. The
default returns all available states in each calculation.

Let $H$ be the full reference-spin matrix and $Q$ the overlaps of
full and reduced spin-adapted configuration state functions (CSFs).
For each determinant the occupied part is unchanged. An external
electron contributes one element of the virtual rotation $R$, with
the same spin on both sides. A determinant without a virtual electron
contributes a Kronecker delta. Applying the CSF transforms gives
$Q^\mathsf{T}Q=I$. Let $g_i(A)=\lambda_i(A)-\lambda_0(A)$ for eigenvalues
in increasing order. With $P=Q^\mathsf{T}HQ$ and compact matrix $B$,

* `truncation` is $g_i(P)-g_i(H)$.
* `rebuilding` is $g_i(B)-g_i(P)$. If `project_dft=True`, this checks
  the compact formula against explicit projection.
* `total` is their signed sum for the same root index. `matrix_error`
  is the largest absolute entry of $B-P$ in Hartree.

The variational bound applies to the ordered eigenvalues of $P$.
Gaps can shift in either direction because the ground energy can move.
`retained_weight` gives $\|Q^\mathsf{T}x_i\|^2$ for each full eigenvector.
`projected_overlap` and `rebuilt_overlap` are squared state overlaps,
with full states on rows and the requested reduced states on columns.
Both axes include the ground state at index zero. A row sum gives the
retained weight only when all reduced states are returned. Sum complete
degenerate blocks before assigning individual lines.

## Compact algorithm

The production option uses the reduced CI matrix only. Write the parent
Hamiltonian as $c_3 H_\mathrm{HF}$ plus the DFT/ROCIS corrections.
The unscaled operator and terms linear in one virtual index transform
directly. The remaining virtual-dependent contributions act within
individual virtual labels before rotation. For a virtual block $M$, let
$D(M)$ zero its off-diagonal entries and define

$$
L(M)=R^\mathsf{T}D(M)R-D(R^\mathsf{T}MR).
$$

Evaluate this linear map with the two sets of diagonal entries.
For active occupied $i$, use batched AO Coulomb and exchange builds from
$C_i C_i^\mathsf{T}$ to obtain the diagonals of $J_i=(ii|ab)$ and
$K_i=(ia|ib)$ in both bases. Define

$$
X_\sigma=L(F^\mathrm{KS}_\sigma-c_3 F^\mathrm{HF}_\sigma),\qquad
C=(X_\alpha+X_\beta)/2,\quad
A_i=(c_3-c_1)L(J_i),\quad B_i=(c_2-c_3)L(K_i).
$$

Add these blocks to the rebuilt matrix in virtual order.

| Class | Correction |
|---|---|
| `is` | zero |
| `sa` from $t$ | $X_\alpha+A_t+B_t$ |
| `ia` from $i$ | $C+A_i+2B_i$ |
| `ista` with $i\to t$, $u\to a$ | $X_\alpha+A_u+B_u+A_i-A_t$ |
| Higher spin from $i$ | $X_\alpha+A_i$ |

For `isa`, start from the all-up determinant of the $i,a$ pair.
Lower spectator $t$ and take its row in the orthonormal `isa` transform
with the fermionic sign of the lowering. Call this row $z_t$ and let
$z=\sum_t z_t$. The spin factors are
$G=\tfrac32\sum_t z_t^\mathsf{T}z_t$ and
$Z_t=z_t^\mathsf{T}z_t+(z_t^\mathsf{T}z+z^\mathsf{T}z_t)/2$.
With spin coupling as the fast index the additive block is

$$
(C+A_i)\otimes I+\tfrac13(X_\alpha-X_\beta)\otimes G+
\sum_t B_t\otimes Z_t.
$$

The extra storage after PNO selection scales with the number of active
occupied orbitals times the square of the retained rank, plus batched AO
work and Fock transforms. The full parent CI, determinant overlap and
state comparison matrices are needed only for the diagnostic. Memory
estimates exclude backend integral caches. Keep scans short when storing
all state overlaps. CPU and CUDA calculations follow the SCF device.

## Reproduction

```bash
python -m pytest -q tests/test_rocis_convergence.py
python -m pytest -q tests/test_rocis_convergence_gpu.py
OMP_NUM_THREADS=1 python -m benchmarks.rocis_projection --workers 4
```

[The tests](../tests/test_rocis_convergence.py) also evaluate determinants
of occupied spin-orbital overlap minors independently for one to four
singly occupied orbitals. The [comparison](../benchmarks/rocis_projection.py)
pairs 22 full-window controls with 138 PNO calculations from the
[ORCA archive](../benchmarks/data/rocis_pno_orca7.json). All 138 ranks
agree. The table gives maximum absolute differences between the two
programs' PNO-induced shifts over the first eight reference-spin gaps.

| Group | Full controls | PNO runs | Gaps | Max difference (Hartree) |
|---|---:|---:|---:|---:|
| `sweep1` def2-SVP | 14 | 98 | 784 | 3.095e-6 |
| `basis1` def2-TZVP | 8 | 40 | 320 | 2.293e-5 |

These groups cover light molecules and PH₂. The comparison excludes
the separate metal controls. Across these 1,104 gaps compact
and explicit projections agreed within $8\times10^{-14}$ Hartree in
gaps and $5\times10^{-13}$ in length strengths. These checks test
the operator restriction and reproducibility of the observed shifts.
They do not establish absolute excitation accuracy against experiment.
See the [ORCA controls](ORCA7_DISCREPANCIES.md#virtual-rotation-in-dftrocis).

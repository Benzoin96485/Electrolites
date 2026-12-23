# Contracted lower-spin ROCIS

For a high-spin reference with $s=2S\ge 2$ singly occupied orbitals,
`lower_space='contracted'` selects **one** spin-adapted state per
closed donor and acceptor pair in the $S-1$ block. The spin-free
dimension is $d(s+v)$ for $d$ selected closed donors and $v$ selected
virtuals. This is an opt-in approximation. The best checked use is a
core hole with an electron added to the singly occupied shell.
Couplings involving virtuals and asymmetric open shells can give large
differences from [ORCA 7.0.0](ORCA7_DISCREPANCIES.md#contracted-lower-spin-rocis).
For absorption, [vary the retained roots](M3_ROCIS_ROOTS.md) and check
the full profile. A [triplet to singlet sum rule](ORCA7_DISCREPANCIES.md#triplet-to-singlet-rocis-coupling)
isolates a separate discrepancy in the SOC step with virtual acceptors.

```python
from pyscf import dft, gto
from electrolites import rocis, rocis_soc

mol = gto.M(atom='P 0 0 0', spin=3, basis='def2-svp', verbose=0)
mf = dft.ROKS(mol, xc='B3LYP5')
mf.grids.level = 4
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
# For these orbitals 2..4 are the 2p shell and 6..8 are singly occupied.
# Recheck orbital character and occupation for each calculation.
opts = dict(lower_space='contracted', dftcis='default')
h = rocis.matrices(mf, orbwin=(2, 4, 6, 8), spin_change=-1, **opts)
assert h['dimension'] == 9 and h['multiplicity'] == 2
xas = rocis_soc.l_edge(mf, (2, 4), lower=9, acceptor_stop=8, **opts)
assert len(xas['energies']) == 4*(1+9)+2*9
```

Use `rocis.analyze(..., lower=n, **opts)` for signed gaps relative to
the lowest **reference-spin CI** root. The spin-free intensity vanishes
for a spin-changing excitation. [SOC](M3_ROCIS_SOC.md) mixes all retained
magnetic sublevels. Include whole multiplets at each cutoff. For
[RIXS](M3_ROCIS_RIXS.md) and valence spectra the donors may also be
[open](#open-shell-donors), on ROKS with
`lower_space='contracted_external'`. All singly occupied orbitals must be acceptors. The ROHF option uses the same
contracted basis without `dftcis`. Existing ROHF `'core'` retains every
allowed spin coupling and open-shell occupation with one closed hole.
For example, five open 3d orbitals and three 2p donors give 15 contracted
quartets versus 150 in the full core space when $v=0$.

## Operator

The spatial excitation $i\to p$ starts from
$a^\dagger_{p\beta}a_{i\alpha}|\Phi\rangle$ at $M=S-1$.
Let $U$ span the null space of $S_+$ for that occupation with
orthonormal columns. Project with $UU^T$ and normalize, keeping the
fermion sign in alpha-then-beta order. Distinct pairs are orthogonal
because they have different occupations. Determinants outside the
single-flip list enter through the projection. ROHF uses the projected
Slater–Condon operator. The determinant matrix is still dense.

For ROKS, use the notation in [DFT/ROCIS](M3_ROCIS_DFT.md).
The off-diagonal elements here are $c_3$ times the same projected HF
matrix on the ROKS orbitals. We use this Hermitian prescription throughout,
including the couplings between the excitation classes. The diagonal
expressions below were compared term by term with ORCA 7.0.0 and with
the supplementary equations of
[Roemelt et al.](https://doi.org/10.1063/1.4804607).
[Three details differ](ORCA7_DISCREPANCIES.md#published-lower-spin-diagonals).
For a singly occupied acceptor $t$, set $A_t=(L_t-K_{tt})/[s(s-1)]$.

$$
\begin{aligned}
D^-_{it}={}&O_t-C_i+x(L_t-L_i/2)+(s-1)L_i/s-c_1J_{it}\\
 &+(c_2-c_1)A_t+
 c_2\left[\frac{L_i}{s}+\frac{L_i-K_{it}}{s-1}\right].
\end{aligned}
$$

For a virtual $a$, write $b=(s-1)/(s+1)$, $d_s=1/[s(s+1)]$,
$w=b+2d_s$ and $g=2/s$. Then

$$
D^-_{ia}=C_a-C_i+w(O_a-C_a)+b(xL_a+C_i-O_i)-d_s L_i
          -c_1J_{ia}+c_2g(L_i+L_a).
$$

For an open donor $t$ and a virtual,

$$
D^-_{ta}=O_a-O_t-c_1J_{ta}
 +\left[x\frac{s-1}{s}+c_2\frac{2s-1}{s(s-1)}\right]L_a-\frac{c_2K_{ta}}{s-1}.
$$

With full exchange and all coefficients one, all three equal the
projected HF diagonal of an ROHF reference. On KS orbitals the Fock
operators differ, so use the ROHF route for bare HF. **This $g$ corrects a [sign error](ORCA7_DISCREPANCIES.md#published-lower-spin-diagonals)
in the original paper**, where $g=2(s-3+4/s)/[s(s+1)]$. ORCA 7.0.0 has the
published value. Restore it for comparisons with

```python
published = rocis.matrices(mf, orbwin=(2, 4, 6, 12), spin_change=-1,
                           lower_exchange='published', **opts)
```

This also works in `rocis.analyze`, `rocis_soc.analyze`, `l_edge` and
`rocis_rixs.analyze`. The correction raises $D^-_{ia}$ by
$8(s-1)c_2(L_i+L_a)/[s^2(s+1)]$ and changes nothing else. With B3LYP,
def2-SVP and the default coefficients that is 0.19 to 0.90 eV for
closed-to-virtual states of Mn²⁺ and P (2p), N and CH₂ (1s) and CH₂
(valence). The three lowest 2p states of Mn²⁺ and P move by less than
0.004 eV.

The same sign enters the ORCA spin-orbit couplings between $S$ and these
$S-1$ functions. Ours are exact, and the mixed levels [differ by up to
0.05 Hartree](ORCA7_DISCREPANCIES.md#origin-of-the-missing-coupling).

### Coefficients after the correction

We keep $(0.18, 0.20, 0.40)$. The correction only acts for $s\ge2$. Of
the 18 complexes in the original fit that leaves [FeCl₆]³⁻ and V(acac)₃.
The others are singlets or V(IV) doublets without an $S-1$ sector. A true refit needs
the experimental spectra as data, which are not published in that form.
[Instead](../benchmarks/rocis_lower_fit.py) we fitted the corrected model to
the L-edge of the published one, with 0.2 eV Gaussians, a free scale and
a rigid shift:

| Reference, def2-SVP | Virtuals | R² with (0.18, 0.20, 0.40) | Refitted | R² |
|---|---:|---:|---|---:|
| [FeCl₆]³⁻ (s=5) | 6 | 0.999994 | – | – |
| VF₃ as V(III) model (s=2) | 4 | 0.9885 | (0.180, 0.195, 0.396) | 0.9894 |
| | 8 | 0.9894 | (0.180, 0.191, 0.399) | 0.9902 |

The refit moves no coefficient by more than 0.01, the precision to which they
were published, and recovers less than a tenth of the difference. New
coefficients could not compensate the sign and are not needed. For
scale, raising $c_2$ or $c_3$ by 0.02 in the published VF₃ model gives R² of
0.997 to 0.998. The searches stopped at 70 evaluations.

For [compact PNO projection](M3_ROCIS_PROJECTION.md), the $ia$ and $ta$
classes rotate. Write $\Delta$ for the rotated parent diagonal minus
the diagonal rebuilt in the reduced basis. Per closed donor add

$$
\Delta[C_a+w(O_a-C_a)-c_3 C_{Ha}+(c_3-c_1)J_{ia}
       +(bx+c_2g-c_3(s+2)/(2s))L_a].
$$

Per open donor add

$$
\Delta\left[O_a-c_3O_{Ha}+(c_3-c_1)J_{ta}+\frac{(c_3-c_2)K_{ta}}{s-1}
 +\left(x\frac{s-1}{s}+c_2\frac{2s-1}{s(s-1)}-c_3\frac{s}{s-1}\right)L_a\right].
$$

The HF factor follows from coupling the triplet hole and particle
to the spin $S$ spectators to give $S-1$. The triplet–spectator
spin dot product is $-(S+1)$. Each constituent has half that expectation
and the exchange coefficient per spectator is $(S+1)/s$.

## Open-shell donors

The donor window may include singly occupied orbitals. This adds
the metal d→d spin flips to RIXS final states and valence spectra.
Choose windows as usual, with all singly occupied orbitals among the
acceptors:

```python
from pyscf import scf
from electrolites import rocis_rixs

mol = gto.M(atom='C 0 0 0; H 0 .96 .56; H 0 -.96 .56', spin=2, basis='def2-svp', verbose=0)
hf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
# 1s core, valence donors 1..4 with open orbitals 3 and 4, acceptors up to 7.
r = rocis_rixs.analyze(hf, (0, 0, 1, 4, 0, 7), lower=24, higher=9,
                       lower_space='contracted', soc_scale=1.)
print(len(r['sectors'][-1]['coeff']), len(r['intermediate']), len(r['inelastic']))
```

The space is the span of $a^\dagger_{p\beta}a_{q\alpha}|\Phi\rangle$
projected on $S-1$, for closed and open donors $q$. With all $s$ open
orbitals as donors it has $(d+s)(s+v)-1$ states, because the sum of the
$s$ flips without an orbital change is the lowered reference and drops
out. Labels are `is`, `ia`, `ss` and `sa`. `('ss',)` marks the $s-1$
spin couplings of the reference occupation. They are kept in full for
any selection of open donors, so that a smaller window is a subset in
[window scans](M3_ROCIS_WINDOWS.md).

- With all open donors the energies do not change under rotations of
  the open orbitals, unlike `'singles'`. For open donors and acceptors
  alone the space is exactly the $S-1$ part of CAS($s$,$s$).
- `'contracted'` is a subspace of `'singles'`, which is a subspace of
  `'complete'`. `'core'` still needs closed donors.
- `'contracted_external'` omits the `ss` states, leaving the `is`, `ia`
  and `sa` classes of the published method. With open donors it is the only
  $S-1$ space on ROKS, because no DFT/ROCIS diagonal for open-to-open flips is published.
  **It has no d→d spin flips**, so it cannot give those RIXS final states.
  Use ROHF with `'contracted'` for them. The missing `ss` couplings
  also shift the other roots. Without open donors both names give the
  same space.
- **One spin flip per pair is a poor description of core-excited
  states with many open shells.** Check it against `'singles'` or
  `'complete'` in a small window.

| 2p3d RIXS, def2-SVP, full SOC | S−1 space | S−1 CSFs | Lowest S−1 gaps, eV | Relative L¹ | Area ratio |
|---|---|---:|---|---:|---:|
| VF₃ (d², S=1), d donors | none | 0 | – | 0.385 | 0.822 |
| | contracted | 54 | 1.2991, 1.3369, 2.2440 | 0.268 | 1.015 |
| | singles | 81 | 1.2991, 1.3369, 2.2440 | 0.212 | 0.980 |
| | complete | 135 | 1.2991, 1.3369, 2.2440 | 0 | 1 |
| VF₃ with ligand donors | none | 0 | – | 0.357 | 0.815 |
| | contracted | 230 | 1.3144, 1.3631, 2.2921 | 0.250 | 1.003 |
| | singles | 401 | 1.3137, 1.3525, 2.2867 | 0.191 | 0.980 |
| | complete | 743 | 1.2786, 1.3186, 2.2484 | 0 | 1 |
| MnF₂ (d⁵, S=5/2), d donors | none | 0 | – | 0.930 | 0.113 |
| | contracted | 79 | 3.4496, 3.4496, 3.6097 | 0.864 | 1.362 |
| | singles | 394 | 3.4484, 3.4489, 3.6070 | 0.535 | 1.145 |
| | complete | 2284 | 3.4456, 3.4456, 3.5912 | 0 | 1 |

The [benchmark](../benchmarks/rocis_lower_open.py) includes S and S+1,
natural core widths and 0.3 eV final widths, with `'complete'` as the
comparison. It is the largest space here, not a converged limit. The
d→d gaps of `'contracted'` agree within 0.08 eV. The intensities do
not: for MnF₂ omitting S−1 loses 89% of the inelastic area and
`'contracted'` still misses the distribution. Its cost
is small. On an A100 the MnF₂ points took 9, 9, 15 and 175 s, with
workspace estimates of 2.4, 3.0, 6.0 and 46 GB.

[Tests](../tests/test_rocis_lower_open.py) build every projected flip as
an FCI vector for up to five open orbitals and compare the span and the
Hamiltonian. They also check rotations, the CAS limit, window scans and
CPU against GPU. See the
[ORCA comparison](ORCA7_DISCREPANCIES.md#lower-spin-with-open-shell-donors).

## Reproduction

[Tests of the sign, the spin function and the ORCA
matrix](../tests/test_rocis_lower_virtual.py) cover `lower_exchange`. [Tests](../tests/test_rocis_lower.py) construct projected FCI vectors
using $(\hat S^2-S(S+1))(\hat S^2-(S+1)(S+2))$. These factors remove
the only higher spins reachable from the spin flip. The tests contract
the full electronic Hamiltonian on those vectors and subtract the HF
expectation of the same determinant. [PNO tests](../tests/test_rocis_convergence.py)
use determinants of orbital overlap minors to check the reduced operator.

```bash
python -m pytest -q tests/test_rocis_lower.py tests/test_rocis_convergence.py
python -m pytest -q tests/test_rocis_dft_gpu.py
work=$(mktemp -d "${SCRATCH:?}/rocis-lower.XXXXXXXX")
export TMPDIR="$work" PYSCF_TMPDIR="$work"
export CUPY_CACHE_DIR="$work/cupy" CUDA_CACHE_PATH="$work/cuda"
export ELECTROLITES_CACHE="$SCRATCH/electrolites-cache/build"
python -m benchmarks.rocis_lower --decks "$work"
```

On a compute node, run ORCA 7.0.0 as `orca calc.inp >calc.out 2>calc.err`
and `orca_2mkl calc -molden` inside each generated case directory.
Keep the input, output and Molden files together. The following commands
check the reference tables and replay the exported orbitals with PySCF.

```bash
python -m benchmarks.rocis_lower --extract "$work" >"$work/controls.json"
cmp benchmarks/data/rocis_lower_orca7.json "$work/controls.json"
OMP_NUM_THREADS=1 python -m benchmarks.rocis_lower --fixed "$work" --workers 4 >"$work/replay.json"
```

Use the saved tables for quantitative comparisons. A byte comparison
checks exact reproduction and can fail on a different platform or SCF
orientation. The replay measures the residual of the original determinant
on the PySCF grid. It allows up to $3\times10^{-4}$ Hartree for this
diagnostic only. No reference orbitals are optimized in this step.

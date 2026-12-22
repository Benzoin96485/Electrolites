# RIXS maps versus the orbital window

`rocis_convergence.rixs_windows` measures how a
[ROCIS RIXS](M3_ROCIS_RIXS.md) map depends on the valence donors and
the acceptors. One calculation in the largest window supplies every
smaller one without new integrals. For the number of spin-free roots
in a fixed window use the [root scan](M3_ROCIS_ROOTS.md#rixs-maps).

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis_convergence, rocis_rixs

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)
parent = rocis_rixs.analyze(mf, (0, 0, 1, 3, 0, 23), soc_scale=1.)
incident = np.linspace(402., 421., 128)
loss = np.linspace(-1., 35., 128)
windows = [(0, 0, 1, 3, 0, 18), (0, 0, 1, 3, 0, 12), (0, 0, 1, 3, 0, 6), (0, 0, 2, 3, 0, 23)]
scan = rocis_convergence.rixs_windows(parent, windows, incident, loss, gamma_ev=.4, fwhm_ev=.4)
for p in scan['points']:
    print(p['window'], p['retained'], round(p['edge_gap'], 3),
          round(p['relative_l1']['total'], 4), round(p['area']/scan['area'], 4))
```

The printed relative differences are 0.2267, 0.7294, 1.3873 and 0.5764,
with 0.9373, 0.7840, 0.5100 and 0.9097 of the parent area. Even the
nitrogen K-edge map of this small molecule needs most of the def2-SVP
virtuals and all three donors.

## Use

* The parent is a `rocis_rixs.analyze` result that keeps **all roots**
  of each spin sector. For the reference spin this is the default
  `nroots=None`. Request the full number for `higher` and `lower`. A
  truncated parent raises an error, because its roots do not span the
  smaller windows exactly. For a space too large to diagonalize fully,
  run separate `rocis_rixs.analyze` calls.
* Windows have six indices as in `rocis_rixs.analyze`, lie inside the
  parent window and keep its core donors. S+1 is dropped in a window
  without virtual acceptors. ROHF, [DFT/ROCIS](M3_ROCIS_DFT.md) and all
  lower-spin spaces work. [Core PNO](M3_ROCIS_PNO.md) parents are
  rejected because their virtuals change with the window.
* `counts` optionally adds a root cutoff `(nroots, higher, lower)`, one
  for all windows or one for each.
* Grids, widths, `excluded` points, `l1`, `relative_l1`, `area` and
  `peak` follow the [root scan](M3_ROCIS_ROOTS.md#rixs-maps). The parent
  map is the comparison, not the basis-set limit.
* `ground_shift` is the rise of the CI ground state above that of the
  parent. `root_energy` starts at the ground state of the point.
* **Check `edge_gap`.** It is the smallest orbital energy difference in
  Hartree across a window edge between orbitals of equal occupation, or
  `None` without such an edge. Near zero, the window splits a
  degenerate shell and the map depends on an arbitrary rotation. Two
  programs or two SCF runs can then disagree.

## Method

The orbitals, the density and hence all operators in the determinant
space stay fixed. The CSFs of a smaller window are a subset of the
parent CSFs. Let $C$ hold the complete real spin-free eigenvectors
of one spin sector with rows on roots, $S$ select the CSF columns, and
$E$ hold the parent root energies. Each point solves

$$
\left(S^\dagger C^\dagger E C S\right) x = x\,\varepsilon,\qquad
T = C S x\otimes I_{2S+1},
$$

and joins the sectors. Here $T^\dagger T=1$. The state interaction
matrix becomes $T^\dagger H T$ and its mixed vectors are $T U$ in the
parent basis, which gives both dipole legs. The core-hole operators
transform in the same way, so [level widths](M3_ROCIS_RIXS.md#core-hole-widths)
follow each new level. All further steps are those of the root scan.
The core spinors depend on the core donors only and do not change.

## Convergence

Full SOC, S and S+1, 10 K, natural core widths, a final width of 0.4 eV
and def2-SVP ROHF. The relative integrated absolute difference and the
area refer to the first row of each system on the stated grid.

| System and incident range | Donors | Last acceptor | SOC levels | Relative L¹ | Area ratio | Peak ratio |
|---|---|---:|---:|---:|---:|---:|
| TiO⁺ L₂,₃ 460–495 eV | 6–13 | 44 (all) | 2664 | 0 | 1 | 1 |
| | 6–13 | 34 | 1784 | 0.114 | 1.002 | 1.001 |
| | 6–13 | 23 | 816 | 1.004 | 0.655 | 0.595 |
| | 6–13 | 19 | 464 | 1.034 | 0.518 | 0.765 |
| | 10–13 | 44 | 1696 | 0.242 | 0.848 | 0.756 |
| | 11–13 | 44 | 1454 | 0.345 | 0.802 | 0.837 |
| TiF₃ L₂,₃ 460–495 eV | 8–23 | 72 (all) | 7336 | 0 | 1 | 1 |
| | 8–23 | 50 | 3992 | 0.172 | 1.008 | 0.864 |
| | 8–23 | 38 | 2168 | 0.229 | 1.021 | 0.913 |
| | 8–23 | 28 | 648 | 1.013 | 0.537 | 0.831 |
| | 15–23 | 72 | 4634 | 0.294 | 0.773 | 0.758 |
| PH₂ L₂,₃ 130–155 eV | 5–7 | 27 (all) | 926 | 0 | 1 | 1 |
| | 5–7 | 20 | 590 | 0.501 | 0.948 | 1.057 |
| | 5–7 | 10 | 110 | 1.012 | 0.049 | 0.121 |

The area can agree within 2% while the map differs by 23%. For these
systems small acceptor windows do not converge, and the deeper valence
donors 6–9 of TiO⁺ still contribute 24%. The two directions
should be checked separately. The wide PH₂ grid includes transitions to
high virtual orbitals of a small basis, where the map is not physical.
These numbers describe the ROCIS model in def2-SVP only.

## Validation

[Tests](../tests/test_rocis_rixs_windows.py) compare each point with a
separate `rocis_rixs.analyze` and `spectrum` call. They cover S and S+1,
`core` and `contracted` S−1, donors that include a singly occupied
orbital, DFT/ROCIS, root cutoffs, emission grids, polarization, level
widths, three temperatures and rotation of a split degenerate pair.
The [driver](../benchmarks/rocis_rixs_windows.py) repeats all 20 points
of the three systems on the GPU and the 14 points of PH₂ and TiO⁺ on the CPU.
Mixed energies agree within $6\times10^{-13}$ Hartree, level
widths within $2\times10^{-10}$ eV and maps within $2.1\times10^{-11}$ of
the peak, with identical partitions.

Times in seconds exclude SCF, with 16 threads of an EPYC 7763 or one
A100 80 GB. "Separate" repeats all points including the full window.

| System | Device | Parent | Scan | Separate | Workspace estimate (MB) |
|---|---|---:|---:|---:|---:|
| PH₂ | CPU | 3.9 | 1.7 | 2.7 | 376 |
| PH₂ | GPU | 1.2 | 0.46 | 4.7 | 376 |
| TiO⁺ | CPU | 9.2 | 18 | 22 | 2940 |
| TiO⁺ | GPU | 10 | 2.7 | 49 | 2940 |
| TiF₃ | GPU | 61 | 20 | 162 | 22065 |

On the CPU the projection costs almost as much as separate solves. The
advantage there is the common comparison. Raise `max_memory` for large
parents. The default is 4000 MB.

### ORCA window series

ORCA 7.0.0 ran [22 windows](../benchmarks/data/rocis_rixs_windows_orca7.json)
of NH₂, CH₂, PH₂ and TiO⁺ with all reference-spin roots (13 to 97 with
the ground state). As in the [root series](M3_ROCIS_ROOTS.md#orca-root-series),
maps are rebuilt from the printed one-photon moments without SOC, with
0.4 eV widths on 128 × 128 points.

| System | Windows | Partition | Root and SOC levels | Map / peak | Relative L¹ |
|---|---:|---|---:|---:|---:|
| NH₂ K | 7 | identical | $2.7\times10^{-6}$ Eh | $3.5\times10^{-4}$ | $3.2\times10^{-5}$ |
| CH₂ K | 5 | identical | $1.3\times10^{-6}$ Eh | $1.5\times10^{-4}$ | $1.7\times10^{-5}$ |
| PH₂ L₂,₃ | 5 | identical | $3.3\times10^{-7}$ Eh | $3.4\times10^{-4}$ | $1.2\times10^{-5}$ |
| TiO⁺ L₂,₃ | 5 | identical | $8.4\times10^{-7}$ Eh | $3.6\times10^{-4}$ | $4.5\times10^{-5}$ |

The last column compares the truncation effect of both programs. The
map error reflects the printed digits. A first TiO⁺ series ended at
acceptors 16 and 18 and missed the ORCA roots by up to $1.4\times10^{-2}$ Eh.
Acceptor 18 splits a degenerate pair (18, 19). The two programs also
order orbitals 15 to 17 differently, so 16 selected different
orbitals. Windows that end at 17, 19 or 20 agree.

```bash
python -m pytest -q tests/test_rocis_rixs_windows.py
python -m benchmarks.rocis_rixs_windows --systems ph2,tio+ --memory 8000 >cpu.json
python -m benchmarks.rocis_rixs_windows --device gpu --memory 70000 >gpu.json
python -m benchmarks.rocis_rixs_windows --orca >orca.json
```

`--orca-decks "$work"` writes the ORCA inputs. Run
`orca calc.inp >calc.out 2>calc.err` in each directory and extract with
`--orca-read "$work"`.

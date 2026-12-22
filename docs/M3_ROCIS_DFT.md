# High-spin DFT/ROCIS

Use `dftcis` with a converged **high-spin ROKS** reference to select a
three-parameter Hamiltonian in the [ROCIS basis](M3_ROCIS.md). The
available spins are $S$, $S+1$ and [contracted $S-1$](M3_ROCIS_LOWER.md),
without open-to-open flips. The $S-1$ diagonal corrects a sign of the original paper, see `lower_exchange` there. The default ROHF path is unchanged.
This is an experimental implementation of the high-spin convention.
It reproduces many small ORCA 7 energy and intensity controls. See
[the differences](ORCA7_DISCREPANCIES.md#high-spin-dftrocis) before
using it for an edge assignment.

## Example

```python
from pyscf import dft, gto
from electrolites import rocis, rocis_soc

mol = gto.M(atom='C 0 0 0; H 0 .96 .56; H 0 -.96 .56',
            spin=2, basis='def2-svp', verbose=0)
mf = dft.ROKS(mol, xc='B3LYP5')
mf.grids.level = 4
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)
opts = dict(orbwin=(2, 4, 3, 5), dftcis='default')
h = rocis.matrices(mf, **opts)
r = rocis.analyze(mf, higher=1, **opts)
print(h['labels'], h['hamiltonian'])
print(r['energy_ev'], r['f_length'], r['reference_weight'])
soc = rocis_soc.analyze(mf, higher=1, **opts)
print(soc['levels_cm'])
```

* Use `from gpu4pyscf import dft` for a GPU reference. The Hamiltonian
  and CSF transform stay on the SCF device. Analysis returns NumPy
  arrays. Both conventional and consistently fitted J and K work.
  The three coefficients are real numbers in $[0,1]$. Pass a tuple
  to vary them. Results report `dftcis`, `xc`, `hybrid` and
  `orbital_residual`. The example uses the VWN5 variant of B3LYP.
* `'default'` selects $(.18,.20,.40)$. The
  [ORCA 7 manual, §5.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
  describes a fit at B3LYP/def2-TZVP(-f). The example is a small matrix
  check. Changing the basis, functional or application requires separate
  assessment of the model.
* Use the same keyword with [SOC and L₂,₃ absorption](M3_ROCIS_SOC.md)
  or [two-window RIXS](M3_ROCIS_RIXS.md). Provide three verified 2p
  donors to `rocis_soc.l_edge`. Include complete multiplets when
  truncating roots. The scales act before state interaction. The SOMF
  integrals, electric dipoles and coherent scattering sums retain their
  original definitions.
* Check the SCF state, the orbitals at every window boundary and the
  reference weight of the lowest spin-free root. A weight close to zero
  means a different configuration supplies the initial state. In the
  `micro/nh2-0-pbe-d` control this happens even with default scales.
  `ground_shift` is relative to the reference determinant. `ground_energy`
  adds this shift to `mf.e_tot` and includes the lowest SOC shift for
  state interaction. Only gaps and spectral properties have been tested
  against the external controls. For a degenerate initial state use
  `matrices` to retain the whole subspace.

## Matrix convention

[Roemelt et al. (2013)](https://doi.org/10.1063/1.4804607) introduce
DFT/ROCIS. Equation 5.86 in the manual specifies the scalar example.
The remaining formulas below describe the convention reconstructed
from coefficient sweeps and checked against the executable. They
have not been verified against the full journal derivation.

Let $i,j$ be closed, $t,u$ singly occupied and $a,b$ virtual. Use
$C_p=(F^\alpha_{pp}+F^\beta_{pp})/2$ and $O_p=F^\alpha_{pp}$ from
the two physical KS matrices. The common HF matrices $F_H$ use the
same ROKS determinant, including spectators, with full exchange and
no additional SCF. Write $J_{pq}=(pp|qq)$, $K_{pq}=(pq|pq)$,
$L_p=\sum_t K_{pt}$, and let $x$ be the global HF exchange fraction.
The program obtains $L_p$ from the HF beta minus alpha diagonal.
Let $H_H$ be the spin-adapted Slater–Condon matrix relative to the
HF expectation on these orbitals. The reference diagonal is zero.

$$
\begin{aligned}
D_{it} &= O_t-C_i+x(L_t-L_i/2)-c_1J_{it}+c_2K_{it},\\
D_{ta} &= O_a-O_t-c_1J_{ta}+c_2K_{ta},\\
D_{ia} &= C_a-C_i-c_1J_{ia}+2c_2K_{ia},\\
D_{itua} &= D_{it}+D_{ua}+c_1(J_{iu}+J_{ta}-J_{ia}-J_{tu}),\\
D^{S+1}_{ia} &= O_a-C_i-xL_i/2-c_1J_{ia}.
\end{aligned}
$$

Between distinct configurations the coupling is $c_3H_H$, with
zero reference coupling to scalar singles. In particular, the
off-diagonal scalar block uses HF Fock elements on the KS orbitals.
The [two-level measurement](ORCA7_DISCREPANCIES.md#high-spin-dftrocis)
distinguishes this from the KS expression in the manual.

For each `isa` pair, write $|p\rangle$ for spin lowering at shell
$p$ in the all-alpha open configuration. Normalized recouplings
$B_t=\sqrt{2/3}(|t\rangle-(|i\rangle+|a\rangle)/2)$ have Gram
matrix $(2I+\mathbf{1}\mathbf{1}^T)/3$. In the orthonormal `isa`
columns $U$, take $W=U^TB$, $G=W^{-T}W^{-1}$. If $v$ is the
corresponding row of $U$ for spin down at $a$, $G=3I/2-3vv^T$.
This avoids an inverse on the device. With $C_H$ the spin-averaged
HF diagonal, the complete block for the pair is

$$
\begin{aligned}
H_{isa} &= (C_a-C_i-c_1J_{ia})I
  +c_2[H_H^{isa}-(C_{Ha}-C_{Hi}-J_{ia})I]\\
 &\quad +[(5/3-2x)L_i+2(O_a-C_a)/3+c_2(L_i+L_a)/3]G,\\
H_{isa,0} &= (2c_3/3)G H_{H,isa,0}.
\end{aligned}
$$

The reference factor in the second line also applies at unit
coefficients. Use the ordinary ROHF path for ab initio ROCIS.
[Independent tests](../tests/test_rocis_dft.py) build the nonorthogonal
spin flips and their exchange terms directly from transformed ERIs.
An orthogonal change of the recoupling basis leaves the projected
operator invariant. A rotation of the *spatial orbitals* can change
the diagonal scaling, even at fixed spin density.

## Scope and verification

The molecular vacuum, real orbitals, memory estimates and dense solver
limits of [ROCIS](M3_ROCIS.md) apply. The additional work includes
one full HF J/K build and dense block updates. Semilocal and global
hybrid references are supported. UKS, range separation, nonlocal
correlation, general spin couplings, open donors in the lower-spin
sector and nuclear derivatives are outside this model. See
[core PNOs](M3_ROCIS_PNO.md) for optional
virtual truncation and its effect on the DFT/ROCIS diagonal. See
[projection and state overlaps](M3_ROCIS_PROJECTION.md) for preserving
the input DFT/ROCIS operator in the reduced space.

```bash
python -m pytest -q tests/test_rocis_dft.py
python -m pytest -q tests/test_rocis_dft_gpu.py
OMP_NUM_THREADS=1 python -m benchmarks.rocis_dft_orca --audit --workers 4
```

The [benchmark](../benchmarks/rocis_dft_orca.py) uses a level-4
PySCF quadrature for the independent comparisons. Orbital-matched
diagnostics use the separate [replay](../benchmarks/rocis_dft_replay.py).
See the [input inventory, metrics and limitations](ORCA7_DISCREPANCIES.md#high-spin-dftrocis).
GPU checks use PBE and PBE0 with independent ROKS solves, both direct
and fitted. They compare the Hamiltonian spectrum, ground-state
weight, absorption, the higher spin and SOC levels.

Two small PBE0/def2-SVP RIXS checks used four host threads and one
A100 40 GB. Both used SOC, all reference-spin roots, a 256 by 257
grid, 0.4 eV pole half-width and 0.4 eV final FWHM. Times in seconds
are the second calculation and the median of five synchronized map
evaluations. The GPU setup cost dominates for these small windows.

| Molecule and window | Device | SCF | Joint states | Map |
|---|---|---:|---:|---:|
| PH₂ `(2,4,5,7,0,14)` | CPU | .390 | .126 | .00771 |
| PH₂ | GPU | 4.191 | 2.738 | .00717 |
| CH₂ `(0,0,1,2,0,8)` | CPU | .273 | .072 | .01898 |
| CH₂ | GPU | 4.645 | 2.512 | .01706 |

The largest CPU/GPU level difference was $2.90\times10^{-9}$ Hartree.
The largest absolute map difference divided by the CPU peak was
$1.76\times10^{-7}$. Reusing the same states on both devices gave
a relative map difference below $3\times10^{-16}$.

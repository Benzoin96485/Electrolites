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
[RIXS](M3_ROCIS_RIXS.md) both donor ranges must be closed. All singly
occupied orbitals must be acceptors. The ROHF option uses the same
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
including the couplings between the two acceptor classes. The diagonal
expressions below are reconstructed from coefficient controls.
They have not been checked against the supplementary equations of
[Roemelt et al.](https://doi.org/10.1063/1.4804607).
For a singly occupied acceptor $t$, set $A_t=(L_t-K_{tt})/[s(s-1)]$.

$$
\begin{aligned}
D^-_{it}={}&O_t-C_i+x(L_t-L_i/2)+(s-1)L_i/s-c_1J_{it}\\
 &+(c_2-c_1)A_t+
 c_2\left[\frac{L_i}{s}+\frac{L_i-K_{it}}{s-1}\right].
\end{aligned}
$$

For a virtual $a$, write $b=(s-1)/(s+1)$, $d_s=1/[s(s+1)]$,
$w=b+2d_s$ and $g=2d_s(s-3+4/s)$. Then

$$
D^-_{ia}=C_a-C_i+w(O_a-C_a)+b(xL_a+C_i-O_i)-d_s L_i
          -c_1J_{ia}+c_2g(L_i+L_a).
$$

As with the reference-spin parameterization, use the ROHF route for
the bare HF operator. Setting all coefficients to one on a KS
determinant changes the virtual-particle diagonal.

For [compact PNO projection](M3_ROCIS_PROJECTION.md), only the $ia$
class rotates. Write $\Delta$ for the rotated parent diagonal minus
the diagonal rebuilt in the reduced basis. Per donor add

$$
\Delta[C_a+w(O_a-C_a)-c_3 C_{Ha}+(c_3-c_1)J_{ia}
       +(bx+c_2g-c_3(s+2)/(2s))L_a].
$$

The HF factor follows from coupling the triplet hole and particle
to the spin $S$ spectators to give $S-1$. The triplet–spectator
spin dot product is $-(S+1)$. Each constituent has half that expectation
and the exchange coefficient per spectator is $(S+1)/s$.

## Reproduction

[Tests](../tests/test_rocis_lower.py) construct projected FCI vectors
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

# Relaxed Skala excited-state densities

For an isolated real [TDA](M6_SKALA_TDA_GRADIENTS.md) or
[adiabatic Casida](M6_SKALA_CASIDA_GRADIENTS.md) root, `td.state_density`
returns the derivative of the excited-state energy with respect to a
symmetric one-electron potential. A single adjoint solve gives the
density for arbitrary such probes. Use a converged Skala reference in
vacuum and retain neighboring roots for the gap check.

```python
import os
import numpy as np
from pyscf import gto
from electrolites import skala

mol = gto.M(atom="N 0 0 0; H 1.021 .03 0; H -.285 .996 .055",
            spin=1, basis="sto-3g", verbose=0)
mf = skala.ks(mol, os.environ["ELECTROLITES_SKALA_CPU"], level=0)
mf.conv_tol_grad = 1.e-7
mf.kernel()
assert mf.converged
td = mf.TDDFT()                  # or mf.TDA()
td.conv_tol = 3.e-7
td.kernel(nstates=3)
d = td.state_density(state=1, tol=1.e-8)
s = mf.get_ovlp()
print(np.einsum("sij,ji->s", d["total"], s))
r = mol.intor_symmetric("int1e_r", comp=3)
print(-np.einsum("xij,sji->x", r, d["difference"]))
```

## Contents

All matrices are real, symmetric NumPy arrays in AO order with shape
`(2, nao, nao)`. The first axis lists alpha and beta. The same result
is available through `td.Gradients(tol=...).state_density(state)`.

| Key | Interpretation |
|---|---|
| `ground` | Occupied spin projectors $P_\sigma$ |
| `transition` | Symmetric time-even transition density $T_\sigma$ built from $X+Y$ |
| `unrelaxed_difference` | Change $Q_\sigma$ before orbital relaxation |
| `relaxation` | Occupied–virtual contribution from the adjoint equation |
| `difference` | Excitation energy derivative, $Q$ plus relaxation |
| `total` | Total energy derivative, ground plus difference |

Contract `total` with a real symmetric one-electron operator and add any
explicit nuclear term. The electronic dipole uses $-r$. The phase of
`transition` follows the chosen eigenvector. Its spin sum vanishes for
an RKS triplet. It only provides the symmetric part needed for position
operators. Velocity and magnetic moments need a different contraction.
The density is an energy derivative and its natural occupations need
not lie between zero and one per spin.

The UKS response permits different external operators for each spin.
For an RKS singlet or triplet the two equal blocks of `total` represent
a spin-independent perturbation within the restricted model. They
carry no information about a perturbation breaking the spin symmetry.
The ground and total traces with the overlap give the electron counts.
The other four traces vanish separately in both spins.
`trace_error` reports the maximum absolute error in the ground,
transition, unrelaxed and relaxation traces.

## Adjoint equation

Keep the normalized excitation fixed in a rotating MO basis. Write the
Rayleigh quotient as

$$
\omega = Q:(h+J[P]) + T:J[T] +
\left.\partial_z^2 E_{\rm xc}[P+zT+z^2Q/2]\right|_{z=0}.
$$

Spin sums apply to the two terms outside the XC functional. For each
spin, $Q$ adds the occupied depletion and virtual population of $X$ and
$Y$ separately. There is no $X Y$ interference term in $Q$.
Differentiate the scalar XC curvature with respect to the three input
matrices. Supplement those derivatives by $J[Q]$, $2J[T]$ and
$h+J[P]$ to obtain symmetric matrix derivatives $G_P,G_T,G_Q$.

For occupied and virtual coefficient matrices $o,v$ a vo rotation
$u$ moves each AO matrix by $W D+D W^\mathsf{T}$, where
$W=(v u o^\mathsf{T}-o u^\mathsf{T} v^\mathsf{T})S$. The orbital source
for one spin is

$$
b=2 v^\mathsf{T} (K-K^\mathsf{T})o,\qquad
K=(G_P P+G_T T+G_Q Q)S.
$$

Add the sources in RKS, stack them in UKS. Solve the static orbital
equation $L Z=-b$ with the same self-adjoint kernel as in the forward
electric response. For a perturbation $V$, the relaxation energy is
$Z:(v^\mathsf{T} V o)$. The symmetric density therefore receives
$(v Z o^\mathsf{T}+o Z^\mathsf{T}v^\mathsf{T})/2$. Split this term
equally between spins in RKS. The returned `response_residual` is for
this solve. `energy_error` compares the reconstructed quotient with
the excitation energy. The reference consistency, isolation and
stability guards are shared with the gradient driver.

## Independent checks

[Microsoft CPU calculations](../benchmarks/data/skala_density_ref.json)
use fresh SCFs for both signs of three step sizes and diagonalize dense
spin response matrices. Ground determinants and roots are matched by
explicit overlaps. The 36 calculations use STO-3G at grid level zero
for H₂O and NH₂. The two common potentials and two additional
spin-selective NH₂ potentials yield 32 contractions over 12 roots.
Each sample tests the ground, excitation and total energy derivatives.

| Largest absolute error, both devices | Atomic units |
|---|---:|
| All central slopes | 1.39e−4 |
| Four-point slope, steps 0.002 and 0.001 | 6.02e−5 |
| Four-point slope, steps 0.001 and 0.0005 | 1.04e−4 |
| [CPU](../benchmarks/data/skala_density_cpu.json) vs [CUDA](../benchmarks/data/skala_density_cuda.json) contractions | 2.52e−7 |
| Difference dipole against three forward orbital solutions | 1.05e−7 |

Reducing the step amplifies numerical noise. For the second common
probe in water, even the ground energy central slopes differ from the
SCF expectation by −6.60e−6, +2.78e−5 and −4.05e−5 in order of
decreasing step. Dropping relaxation can change the excitation
derivative by 0.253. The [double-precision controls](../tests/test_skala_response.py)
test the independent energy slopes at 3e−6, electron conservation, an
empty beta space, translations and stale-root detection.

Run the first command in a CPU environment with Microsoft's `skala`
package. The remaining commands use the [verified checkpoints](M6_SKALA.md)
with Electrolites. Archived checks need neither checkpoint.

```sh
python -m benchmarks.skala_density_check --reference --checkpoint "$ELECTROLITES_SKALA_CPU" --out ref.json
python -m benchmarks.skala_density_check --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python -m benchmarks.skala_density_check --device cuda --checkpoint "$ELECTROLITES_SKALA_CUDA" --out cuda.json
pytest -q tests/test_skala_response.py tests/test_skala_tda.py
```

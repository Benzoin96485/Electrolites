# MP5 energies, relaxed densities and analytic gradients

D08 of the [development plan](Electrolites_Next_Development_Plan.md).
[mp5](../electrolites/mp5.py) implements all terms through fifth order
for real molecular RHF and UHF references. For third and fourth order
alone see [cc_family](M5_CC_FAMILY.md) and its
[gradients](M6_CC_FAMILY_GRAD.md).

## Usage

```python
from pyscf import gto, scf
from electrolites import mp5

mol = gto.M(atom="N 0 0 0; H .1 .8 .63; H 0 -.85 .6", spin=1, basis="cc-pvdz")
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
r = mp5.kernel(mf, frozen=1, gradient=True)
assert r.converged
print(r.e_tot, r.e_corr, r.increments, r.parts)
print(r.de, r.dipole, r.residual)
```

- `e_tot` includes the SCF energy. `e_corr` sums `e2`, `e3`, `e4` and `e5`
  in `increments`. These are individual corrections in hartree. `parts`
  resolves fourth and fifth order by excitation rank.
- The default computes energy only. `density=True` adds the relaxed
  spin-resolved *total* AO density `dm1` with shape `(2,nao,nao)`, the
  permanent dipole at the coordinate origin in Debye and the correlation
  energy reconstructed from the integral derivatives (`e_density`).
  `gradient=True` includes all these and `de` in hartree/bohr.
- `frozen` counts lowest-energy occupied orbitals **per spin**. The
  orbital response includes their mixing with active occupied orbitals.
  `auxbasis="cc-pvdz-ri"` fits the correlation integrals, independently
  of the SCF integrals. With RI, the gradient differentiates the three-center
  integrals and the metric. The SCF may itself use density fitting.
- `backend="cpu"` runs the tensors in NumPy. `backend="gpu"` runs the
  spin contractions, triples, fitted MO integrals, adjoints and Fock
  derivatives in CuPy on one CUDA device. `"auto"` follows the reference
  arrays. AO integrals, AO
  back-transformation, orbital response and returned properties are on
  the host for both paths. GPU4PySCF references are copied to the host
  for those steps.

## Equations

The excitation-rank classification follows
[Raghavachari, Pople, Replogle and Head-Gordon, J. Phys. Chem. **94**, 5579–5586 (1990)](https://doi.org/10.1021/j100377a033).
The following form uses the $2n+1$ rule with $n=2$. With normal ordering
about the HF determinant $|0\rangle$, let $W=H-E_\mathrm{HF}-F_N$.
The diagonal $D_r$ sums occupied energies minus virtual energies in an
excitation of rank $r$. $P_r$ projects onto that rank. Products below
are determinant inner products. In canonical orbitals the wavefunction
through second order in intermediate normalization is

$$
\begin{aligned}
 t&=D_2^{-1}P_2 W|0\rangle=T_2^{(1)}|0\rangle,\\
 X&=(s,d,u),\qquad X_r=D_r^{-1}P_r Wt,\qquad r=1,2,3,\\
 q&=\tfrac12(T_2^{(1)})^2|0\rangle,\qquad
 \Psi^{(1)}=t,\quad\Psi^{(2)}=X+q .
\end{aligned}
$$

Here $u$ denotes triples. In the quadruples source two disjoint pairs
can be excited in either order. Their denominators sum to the quadruple
denominator, giving the product above. The correlation increments are

$$
\begin{aligned}
 E_2&=\langle0|W|t\rangle,\qquad E_3=\langle t|W|t\rangle,\\
 E_4&=\langle X|W|t\rangle+C,\qquad
 C=\langle q|W|t\rangle-E_2\langle t|t\rangle,\\
 E_5&=\langle X+q|W|X+q\rangle
       -2E_2\langle t|d\rangle-E_3\langle t|t\rangle .
\end{aligned}
$$

`e4_s`, `e4_d`, `e4_t` and `e4_q` are the four fourth-order terms
with `e4_q` equal to $C$. The fifth-order pairs are `ss`, `ds`, `ts`,
`dd`, `td`, `qd`, `tt`, `qt` and `qq` with the prefix `e5_`.
Off-diagonal pairs count both orders. `qd` includes the subtraction
proportional to $E_2$ and `qq` the subtraction proportional to $E_3$.
Thus a Q component can be nonzero even for two electrons.

[The linked table](../electrolites/_mp5_terms.py) uses chemist's Coulomb
integrals. To expand $q_{ijkl}^{abcd}$, choose one of three partitions
of $ijkl$ into ordered pairs and one of six assignments of the first
pair's two virtuals. Multiply the two doubles by the parities of both
permutations. In matrix elements with $q$, products disconnected from
the integral cancel the normalization terms above. Combining equivalent
contractions leaves 5 Q–D, 8 Q–T and 42 Q–Q scalar terms before spin
blocking. [An explicit rank-eight test](../tests/test_mp5_terms.py)
checks the expansion including its normalization subtractions.

Spin is conserved within both ERI pairs. Each antisymmetric amplitude
is stored in blocks with alpha labels first among holes and particles.
The scalar-product weight of a block with $a$ alpha and $b$ beta holes
is $1/(a!b!)^2$. RHF stores only $a\ge b$ and doubles the weight when
$a>b$. Within a spin block, exchanging like-spin indices changes the
sign. The contraction code uses this to combine duplicate spin assignments.

### Response

[The amplitude algebra](../electrolites/_mp5_moments.py) differentiates the
scalar energy with respect to $W$ and $F$. Define $A(X,t)=\langle X|W|t\rangle$
and $B=C+E_5$. Form the stationary functional by adding
$\langle\lambda_t|P_2 W|0\rangle-\langle\lambda_t|D_2|t\rangle$
and $A(\lambda_X,t)-\langle\lambda_X|D|X\rangle$ to the correlation
energy. With gradients projected and divided by the block metric, its
two backward substitutions are

$$
\begin{aligned}
 \lambda_X&=X+D^{-1}\nabla_X B,\\
 \lambda_t&=t+2d+D_2^{-1}
  \left[\nabla_t B+\nabla_t A(X+\lambda_X,t)\right].
\end{aligned}
$$

The code accumulates one copy of $d$ within the latter contraction by
adding $t$ to its left doubles. Each denominator contributes
$-\langle\lambda|\delta D|x\rangle$ for the matching amplitude $x$.
All occupied–occupied and virtual–virtual Fock derivatives are kept,
including off-diagonal entries. A useful homogeneous scaling check is

$$F:\partial_F E_\mathrm{corr}+W:\partial_W E_\mathrm{corr}
     = E_\mathrm{corr}.$$

The AO derivative and HF Z-vector reuse
[cc_family_grad](../electrolites/cc_family_grad.py). `residual` is
the norm of the gap-preconditioned orbital-response residual.
Check `converged` before using properties. The default `z_tol` is $10^{-9}$.

## Computational limits

[The contraction planner](../electrolites/_mp5_tensor.py) enumerates
pair contractions of the four- and five-factor linked scalars. Each
diagram has a path with pair intermediates of at most four indices.
The planner also considers six-index intermediates when a sum over
occupied indices is cheaper than a sum over all virtuals. It chooses
by work within the storage bound. The work scales as $O(N^8)$.
The largest amplitude arrays are triples
with $O(o^3v^3)$ storage for $o$ occupied and $v$ virtual orbitals.
No determinant space or explicit quadruples are built in production.

`max_memory` is an array budget in decimal MB, default `mf.max_memory`.
The estimate in `estimated_bytes` includes the main tensors, packed or
fitted transformation and derivative work. It excludes existing SCF
arrays, libraries and allocator overhead. Set a budget below available
memory on the host. The GPU path also checks available device memory.

If dense blocks exceed the budget, the [storage planner](../electrolites/_mp5_storage.py)
streams four-virtual integrals and their derivatives in slabs. Fitted
jobs form each slab from the three-index factors and immediately reduce
its derivative back into those factors. Unfitted jobs retain the packed
exact ERIs. Additional index cuts bound the intermediate arrays of Q–Q
terms, even when their integrals have occupied labels. The triples,
other ERI blocks and AO work must still fit.

`mp5.memory(mf, **options)` estimates dense storage before running
the SCF. Pass `vvvv_block=1` for the narrowest streamed option.
The same keyword in `kernel` sets a maximum width. The result reports
the chosen width in `r.vvvv_block` or `None` for dense storage.
For example, the 110-orbital RI job below has a dense estimate of
13,590 MB. With a 1,400 MB budget it selected width 10 and estimated
1,300 MB. On the A100, an 850 MB array budget selected width 6 and
estimated 803 MB. Both returned −1.168044494153 Eh. The array budget
excludes the runtime itself. For example, peak host RSS in the GPU job
was about 1.1 GB, including SCF and CUDA libraries.

```python
mol = gto.M(atom="H 0 0 0; H .09 .06 .84", basis="cc-pv5z")
mf = scf.RHF(mol)
opts = dict(auxbasis="cc-pv5z-ri", gradient=True)
print(mp5.memory(mf, **opts), mp5.memory(mf, **opts, vvvv_block=1))
mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
r = mp5.kernel(mf, **opts, max_memory=1400)
print(r.e_tot, r.de, r.vvvv_block, r.estimated_bytes)
```

Use converged, real canonical RHF or UHF orbitals in vacuum with at least
one virtual orbital. Both orientations of a fully polarized UHF reference
are allowed. For a single electron the correlation correction vanishes.
The module requires a positive occupied–virtual gap above $10^{-9}$ Eh. Nearly
degenerate frozen–active occupied boundaries (below $5\times10^{-4}$ Eh)
are rejected for response. A small HF gap can make finite-order MP
unreliable even when all arithmetic and response checks pass. The code
does not diagnose convergence of the infinite perturbation series.


## Evidence

### Independent determinant and derivative checks

[Full CI tests](../tests/test_mp5.py) apply the molecular Hamiltonian
in determinant space, subtract the scalar reference and diagonal Fock
excitation energies, and solve the Rayleigh–Schrödinger recurrence
through the **fourth-order wavefunction**. They check each energy
increment and the full excitation-rank split on seven small cases.
They also compare every term through fourth order with `cc_family`,
test spin inversion and the closed-shell limit, and separate two H₂
molecules by 500 bohr for a size-consistency check.

[Response tests](../tests/test_mp5_grad.py) perturb nuclear coordinates
and electric fields, rerun SCF and compare fourth-order central differences
with analytic derivatives to $10^{-7}$ a.u. They cover all electrons,
frozen cores, high spin, RI and DF-SCF. Additional checks include density
traces by spin, translation, rotation and the full integral derivative in
a recanonicalized model with off-diagonal Fock perturbations.
[Device tests](../tests/test_mp5_gpu.py) compare CPU and CUDA including
GPU4PySCF input.

### ORCA 7.0.0

The [replay](../benchmarks/mp5.py) and
[small numeric archive](../benchmarks/data/mp5_orca7.json) retain
the geometry in Å, spin ($N_\alpha-N_\beta$), frozen count, energies,
gradients and dipoles for 19 `UHF AUTOCI-MP5 EnGrad` jobs. The
[ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html),
table 3.57, p. 426 lists MP5 for UHF. Requesting
`RHF AUTOCI-MP5` on H₂ was rejected by 7.0.0. The comparisons therefore
use its UHF solution also for closed shells and RHF here for those systems.

H₂, LiH, BeH, H₂O, NH₂ and triplet CH₂ use 6-31G. The latter three
also use cc-pVDZ. All but H₂ have all-electron and one-frozen-pair
runs. For Li and Be, `NewNCore` sets the number of frozen electrons
explicitly. Two additional 6-31G controls request `Conv`. All 19 jobs
request the relaxed density, use `ExtremeSCF` and do an analytic gradient.

| Largest absolute difference | CPU | A100 |
|---|---:|---:|
| Total energy, Eh | 4.03e−10 | 4.03e−10 |
| Any individual order, Eh | 4.82e−10 | 4.82e−10 |
| Gradient, Eh/bohr | 4.98e−9 | 4.98e−9 |
| Dipole, $e a_0$ | 8.90e−9 | 8.90e−9 |
| Internal density energy check, Eh | 3.89e−16 | 5.69e−16 |
| Preconditioned Z residual | 2.30e−10 | 2.30e−10 |

As an additional scale check, frozen-core H₂O and NH₂ in cc-pVTZ
(58 orbitals) gave energies of −76.33087594086 and −55.79271194569 Eh
on both hosts and devices. These two are internal comparisons.

### ORCA stored-integral controls

The benchmark keeps 12 additional single-variable controls in `controls`.
These follow up the [previous UHF AUTOCI observation](M5_CC_FAMILY.md).
On H₂O with no frozen core and `VeryTightSCF` the only change between
the first two numeric columns was adding `Conv`. These are the
**third-order increments** from `AUTOCI-MP3` and the status of a separate
`AUTOCI-MP5` single point.

| Basis | Direct $E_3$, Eh | Conv $E_3$, Eh | Direct $E_5$, Eh | Conv MP5 |
|---|---:|---:|---:|---|
| 6-31G | −0.001458015071 | −0.047280198263 | −0.000709149410 | aborted |
| cc-pVDZ | −0.006694105632 | −0.064200595550 | −0.000537439540 | aborted |

- SCF energies differed by under $2\times10^{-13}$ Eh. $E_2$ agreed to
  printed precision for MP3. Both MP5 failures reported
  `TransformContainer_4_2_2x_CtM() failed to Cont.GetLocMatrix()` at
  `orca_mdci/mdci_alcomp_util.cpp`, line 8102.
- With `Conv` still present for 6-31G, changing **only** the density
  request to `%autoci STol 1e-9 density relaxed end` recovered all direct
  MP3 and MP5 increments. Adding only `EnGrad` to the original job
  also recovered them. All four still reported conventional SCF integrals.
- The anomalous jobs printed `SHARK K-TRAFO CONVENTIONAL`. The successful
  conventional controls used the J transformation without that K step.
  This narrows the issue to a path selected for conventional single points.
  The logs alone cannot establish the internal cause.
- A full 1,656,369-determinant recurrence for H₂O/6-31G gave
  $E_3=-0.001458014432$ and $E_5=-0.000709149610$ Eh at tighter SCF
  convergence. The largest difference in any resolved component from
  this implementation was $2.34\times10^{-12}$ Eh. That independently
  supports the direct branch. For comparisons with this ORCA build,
  use direct integrals or explicitly request the relaxed density.

### Reproduction

Run from the repository root. The first two commands use only the
checked-in archive. Generating fresh reference outputs needs ORCA 7.0.0.
Use an empty scratch directory. Expect two error terminations from the
specific MP5 controls above. The extractor checks the input, SCF mode
and error signature and rejects other incomplete jobs.

```bash
python -m benchmarks.mp5
python -m benchmarks.mp5 --gpu
python -m benchmarks.mp5 --inputs "$SCRATCH/mp5-orca" --orca "$ORCA_PATH/orca"
python -m benchmarks.mp5 --extract "$SCRATCH/mp5-orca"
python -m pytest -q tests/test_mp5*.py
```

To repeat the additional 6-31G determinant test outside routine CI,
set `PYTHONPATH=tests:.` and run

```python
from test_mp5 import _reference, _determinants
from electrolites import mp5

mf = _reference("h2o")
increments, parts = _determinants(mf, 0)
actual = mp5.kernel(mf)
print(increments, max(abs(parts[k] - actual.parts[k]) for k in parts))
```

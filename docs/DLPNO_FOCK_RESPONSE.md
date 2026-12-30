# Virtual Fock response in local correlation gradients

The reverse gradients of the local RHF and high-spin QRO models now
propagate the **matrix** derivative of each virtual Fock block. A change
of basis inside a degenerate eigenspace can no longer remove entries
of that derivative. The change covers semicanonical MP2, the LMP2 root,
CCSD, (T0) and iterative (T) in these models. It leaves the energy
formulas, orbital and pair selection thresholds, and public drivers
unchanged.

## Source and scope

* [Pinski, Riplinger, Valeev and Neese, JCP 143, 034108
  (2015)](https://doi.org/10.1063/1.4926879), p. 034108-9, Eq. (18) and
  the following discussion, give the semicanonical PAO amplitudes,
  pair density and energy correction for PNO truncation.
* [Pinski and Neese, JCP 150, 164102
  (2019)](https://doi.org/10.1063/1.5086544), pp. 164102-3 and 164102-5,
  Eqs. (8)–(12) and the PNO constraint, establish the residual and
  invariance of the correction to rotations within either space. On
  p. 164102-7, Eqs. (57)–(61) separate rotations of retained and
  discarded orbitals from rotations **between** them. The localization
  null modes discussed later in that paper concern occupied orbitals.
* [Jiang et al., JCP 161, 082502 (2024)](https://doi.org/10.1063/5.0219963),
  p. 082502-8, Eq. (101), displays the diagonal bare virtual Fock
  contribution in the PNO representation. The text preceding Eq. (114),
  p. 082502-10, describes sorting the (T0) energies, selecting strong
  triplets to account for at least 90% of the sum and regenerating the
  TNOs with separate strong and weak thresholds for iterative (T).

These sources describe the restricted models. The derivation below
differentiates the equations in Electrolites, including their existing spin
blocks, occupation masks, local projections and triples contractions.
It does not establish which conventions another code uses for
open-shell screening or triples. All comparisons below use independently
solved total energies or equivalent tensor equations. No ORCA discrepancy
is inferred from them.

## Rotations and the matrix derivative

In a reference geometry let $U^T F U$ be diagonal. The same **fixed**
$U$ can describe the equations at a nearby geometry with a generally
nondiagonal transformed Fock matrix. An orthogonal change of virtual
coordinates rotates the integrals, projections and amplitudes together.
For a scalar energy the derivative of this change of coordinates cancels.
Evaluating only derivatives of the orbital energies would still lose the
off-diagonal part of $U^T(dF)U$.

For a rectangular doubles block the semicanonical equation is

$$
sT-F_L T-TF_R=K,\qquad s=f_{ii}+f_{jj}.
$$

Here and below $F$ denotes a real symmetric matrix in the fixed frame.
At the reference point $T_{ab}=K_{ab}/D_{ab}$, with
$D_{ab}=s-\epsilon^L_a-\epsilon^R_b$. Write the incoming derivative
as $\bar T$ and $Z=\bar T/D$ elementwise. Differentiating the equation
and contracting with $Z$ gives

$$
\bar K=Z,\quad \bar s=-\langle Z,T\rangle,\quad
\bar F_L=ZT^T,\qquad \bar F_R=Z^TT .
$$

Accumulate both terms for a shared block. Map each matrix derivative back
as $U\operatorname{sym}(\bar F)U^T$ with
$\operatorname{sym}(A)=(A+A^T)/2$. This map also applies to virtual
Fock blocks used explicitly by the CCSD residual. The triples term has
one contraction $Z_{(m)}T_{(m)}^T$ per virtual index $m$, with that index
as the row and the other two as a combined column.

The implicit residual convention is $R=K-sT+F_LT+TF_R+\cdots$. The
Lagrangian $E+\langle\Lambda,R\rangle$ gives the same matrix terms
with $\Lambda$ in place of $Z$, plus the singles outer product
$\lambda_1 t_1^T$ where applicable. The iterative residuals already
differentiate diagonal energies. The new contractions add only their
off-diagonal complement. For a packed triangular residual only the
amplitudes are mirrored. Its multiplier is zero on the unobserved
triangle. The open-shell contractions respect the original spin masks.

`fock_frame.py` groups packed roots by rank, tensor shape and destination
backend. It gathers a batch from the host or the device that owns the
vector. A 128 MiB working estimate limits each batch, allowing at least
one block. This estimate excludes the inputs, returned Fock matrices,
library workspaces and memory pools. A single large block may exceed it.
The packed layout retains block offsets in place of full per-element
index arrays. The comparison with an explicit loop includes mixed
host/device inputs and one-block batches.

## PNO and TNO selection

Let $D$ denote the pair or triplet density, $U_k$ the retained
eigenvectors and $U_d$ the discarded ones. For an infinitesimal change

$$
(dU_k)_{\perp}=U_d B,\qquad
 B_{ba}=\frac{[U_d^T(dD)U_k]_{ba}}{n_a-n_b}
 \quad(a\in k,\ b\in d).
$$

An equally valid choice for the discarded columns is
$(dU_d)_{\perp}=-U_kB^T$. The density thus receives

$$
\bar D=\operatorname{sym}\!\left[
 U_d\left(\frac{U_d^T\bar U_k-\bar U_d^T U_k}
 {n_k^T-n_d}\right)U_k^T
\right],
$$

with the division understood elementwise across the cut. The second
numerator term is present when the energy prefix uses the full
eigenvector matrix. For a complete space this contribution vanishes.
Checkpoint replay still needs the input density to reconstruct the
chosen basis. The zero derivative therefore retains this dependency.

The spin-orbital solver forms prefix energies before the retained rank
is known. `prefix_space` binds the resulting cut once to both the
energy and the orbital path. Each TNO pass can make its own cut even
when it reuses a density. A cut through an unresolved block raises an
error using the existing scale $32 r\,\epsilon_{\rm mach}\max_i|n_i|$
for density dimension $r$. Internal rotations are excluded at **all**
gaps. No internal near-degeneracy cutoff was fitted to the molecules.

### Ties in the iterative triples selection

Electrolites sorts triplets by decreasing absolute unscaled (T0)
contribution and stops when the cumulative fraction **exceeds** 0.9.
This existing strict inequality is kept even for the exactly 90% case.
The derivative follows the parent's strong/weak assignment when replay
permutes equal triplets across that boundary. This requires matching
counts and a peak-to-peak spread at most $10^{-8}$ times the largest
absolute unscaled energy **among the exchanged entries**. The rule acts
only on replay. It neither merges triplets nor changes the energy cut.

The water/6-31G screening regression illustrates why the labels matter.
The two mirror-related lone-pair triplets (2,2,3) and (2,3,3) had
unscaled (T0) contributions $-2.728555238558780\times 10^{-5}$ and
$-2.7285552385588016\times 10^{-5}$ hartree. The strong and weak cuts
retained three and two TNOs, respectively. In the old and new energy
drivers different BLAS thread counts or displacements could exchange
these labels. The regression checks a tie within $10^{-14}$ hartree
at the center and each displacement, matches just these two ranks by
scale, and still checks all other ranks and the independent force.
The numerical tolerance for the force is unchanged.

## Numerical audit

The old column uses a separate tree exported from `fc1c542`. Both
trees use PySCF 2.13, one host BLAS/OMP thread, cc-pVDZ-RI fitting and
independently rebuilt SCF, localized orbitals and local amplitudes. The
electronic thresholds are $10^{-13}$ hartree for SCF, $10^{-10}$ for
the SCF gradient, $10^{-12}$ hartree for the correlation energy and
$10^{-11}$ for the amplitudes. The examples use `MIN_TNOS=1`.
All gradient errors below are maximum absolute errors in hartree/bohr.
The tests do not symmetrize forces.

### Symmetric molecules

`spread` is the largest Cartesian difference after mapping each
hydrogen gradient to the next one by the threefold rotation. `rotation`
compares the entire gradient with a separate calculation after a general
rigid rotation. These checks use the normal PNO cutoffs and 6-31G.
BH₃ and NH₃ use RHF. Planar CH₃ and NH₃⁺ use a UHF reference converted
to QROs and a checked localized minimum. The NH₃ example is pyramidal.

| Molecule | Level | Old spread | New spread | Old rotation | New rotation |
|---|---|---:|---:|---:|---:|
| BH₃ | LMP2 | 3.66e-5 | 1.28e-15 | 4.72e-5 | 1.52e-15 |
| NH₃ | LMP2 | 2.99e-5 | 1.60e-15 | 3.50e-5 | 2.35e-14 |
| CH₃ | LMP2 | 3.92e-5 | 8.89e-16 | 1.47e-4 | 2.94e-15 |
| NH₃⁺ | LMP2 | 6.19e-5 | 1.02e-15 | 3.32e-4 | 4.44e-14 |
| BH₃ | CCSD, (T0), (T), max | 6.08e-5 | 1.71e-15 | 7.13e-5 | 1.39e-14 |
| CH₃ | CCSD, (T0), max | 6.37e-5 | 1.17e-15 | 5.43e-4 | 5.47e-15 |
| CH₃ | (T) | replay stopped | 1.27e-15 | replay stopped | 5.32e-15 |

For the old normally truncated CH₃ (T) calculation the energy and gradient
passes disagreed on the strong-triplet labels. The tied-triplet rule
allows this case to complete. With the four zero thresholds
below both versions could be compared directly. Attempts with
STO-3G for open-shell CCSD did not converge reliably, so the open-shell
force comparisons use 6-31G.

### Independent asymmetric displacements

An exactly symmetric stretch may conceal missing terms by cancellation.
Displace **one** H atom along $v=(0.6,0.5,0.3)$ and compare
$g_H\cdot v$ with $[4d(h/2)-d(h)]/3$, where
$d(h)=[E(x+hv)-E(x-hv)]/(2h)$ and $h=0.002$ bohr. The four energies
are independent of the response driver. `--complete` sets
`T_CUT_PNO`, `T_CUT_PNO_MP2`, `T_CUT_PAIRS` and `T_CUT_ITER` to zero.
This avoids comparing through PNO rank changes when occupations vanish
by symmetry. TNO thresholds, finite local domains, fitting and the
other screening controls remain active.

| Molecule / basis | Level | Old slope error | New slope error |
|---|---|---:|---:|
| BH₃ / 6-31G | LMP2 | 5.25e-6 | 4.18e-11 |
| CH₃ / 6-31G | LMP2 | 2.67e-6 | 4.32e-11 |
| BH₃ / STO-3G | CCSD | 4.57e-6 | 1.06e-12 |
| BH₃ / STO-3G | (T0) | 4.61e-6 | 2.95e-12 |
| BH₃ / STO-3G | (T) | 4.61e-6 | 3.22e-12 |
| CH₃ / 6-31G | CCSD | 1.56e-5 | 4.86e-11 |
| CH₃ / 6-31G | (T0) | 1.55e-5 | 4.64e-11 |
| CH₃ / 6-31G | (T) | 1.55e-5 | 4.81e-11 |

The perturbation parameter $\delta$ below moves the **center** of
the same four-energy test by $\delta v$ before differentiating.
The near-degenerate region still has measurable numerical sensitivity.
In the $\delta=0.05$ control, even the largest old/new difference of
individual gradient components was below $6\times10^{-14}$ for both
BH₃ and CH₃.

| LMP2 / 6-31G | $\delta$ (bohr) | Smallest same-spin PNO Fock gap (hartree) | Old slope error | New slope error | Old rotation | New rotation |
|---|---:|---:|---:|---:|---:|---:|
| BH₃ | 1e-12 | 6.04e-14 | 5.27e-7 | 1.11e-11 | 2.04e-6 | 2.87e-15 |
| BH₃ | 1e-8 | 5.46e-10 | 3.19e-12 | 3.19e-12 | 1.18e-9 | 5.32e-10 |
| BH₃ | 1e-7 | 5.46e-9 | 2.11e-11 | 2.11e-11 | 3.29e-10 | 1.26e-10 |
| BH₃ | 0.05 | 1.07e-3 | 7.34e-12 | 7.32e-12 | 8.04e-15 | 6.13e-15 |
| CH₃ | 1e-12 | 4.30e-14 | 7.95e-7 | 1.05e-12 | 3.15e-6 | 2.73e-15 |
| CH₃ | 1e-8 | 4.45e-10 | 4.28e-11 | 4.28e-11 | 2.93e-10 | 2.47e-15 |
| CH₃ | 1e-7 | 4.45e-9 | 1.88e-11 | 1.88e-11 | 8.99e-11 | 2.78e-15 |
| CH₃ | 0.05 | 2.22e-3 | 4.16e-11 | 4.16e-11 | 2.88e-15 | 2.64e-15 |

All 25 matched center energies agreed exactly as double-precision
values in these one-thread runs. The set comprises the nine normal
cutoff cases by level and species excluding CH₃ (T), the ten
zero-threshold LMP2 centers at $\delta=0,10^{-12},10^{-8},10^{-7},0.05$
for BH₃ and CH₃, and six zero-threshold CCSD/(T0)/(T) centers.
For this last group the smallest TNO Fock gaps in the iterative runs
were $1.44\times10^{-15}$ hartree for BH₃ and $6.55\times10^{-15}$
hartree for CH₃.

### GPU and independent algebra checks

In the initial fixed-Fock implementation a second instability surfaced
on an A100-SXM4-80GB using the CuPy array backend. On a saved BH₃/STO-3G
reference the middle TNO density occupations were
`0.00040093591569989360` and `0.00040093591569991265`.
Their gap of $1.90\times10^{-17}$ exceeded the eigensolver tolerance
$1.45\times10^{-17}$ by little. Both eigenvectors were retained.
The gradient spread was $5.44\times10^{-7}$. Synchronizing GPU reads
or transfers left it above $5\times10^{-7}$. For diagnosis only,
dropping TNO eigenvector derivatives brought it below $2\times10^{-15}$.
Using the cross-space derivative on the same orbitals gave a spread
below $3\times10^{-15}$ **without** dropping the response of truncated
spaces. The full-precision occupation pair appears in
`test_internal_occupations_and_real_cut`, together with an exactly
degenerate case and nonzero derivative checks at two different cuts.

The CuPy array, fused, batched and resident BH₃ (T) profiles passed
at each of 1, 2, 3, 4 and 8 host threads. These are individual profile
checks. The fused CCSD transpose and batched MP2 sources require primary
device 0. The multi-device tests separately exercise sharded PNO/TNO,
local sources and open-shell pullbacks on two physical A100s. The GPU
comparisons in `dlpno_fock.py` start from the same host energy and
orbitals so they isolate differences in the response calculation.
For BH₃ and CH₃ LMP2 at $\delta=0,10^{-7},0.05$ bohr with two host
threads, the largest host/device component difference was
$1.48\times10^{-10}$ hartree/bohr at the near-degenerate BH₃ point.
The four symmetric and asymmetric endpoints agreed within
$10^{-15}$ hartree/bohr. The largest host slope error for those six
points was $6.01\times10^{-11}$ hartree/bohr.

The two-A100 audit passed 33 core, 143 source and 16 additional gradient
tests on this change. The last group includes full GPU energy versus
host energy and adjoints, empty triples, public gradient calls and
independent nuclear differences with truncated spaces. A separate
snapshot including the two-function PAO tie fix from `2584d8f` passed all
43 open-shell local tests and both PAO ordering tests. On the older
PAO implementation one screened-tail displacement had previously
changed the selected PAO column. That ordering fix is separate from
the Fock derivative.

The independent tensor tests form and solve an explicit Kronecker sum
in the original frame for rectangular doubles and cubic triples. They
compare the right-hand side, shift and full symmetric Fock derivatives
at gaps of 0, $10^{-13}$, $10^{-9}$ and 0.2 to absolute tolerance
$2\times10^{-12}$. Separate directional differences perturb the original
matrix, including off-diagonal directions. The projector tests
differentiate $U_k U_k^T$ with both a retained-only and a full prefix
energy. A cut through the unresolved pair must raise.

## Reproduction

Run from a checkout with the package dependencies installed. All
examples write JSON Lines to standard output. The CLI reports signed
slope errors, the full gradient, and minimum SCF, PNO and TNO gaps
where present. A local gap compares two orbitals in the **same** spin
and local block.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/dlpno_fock.py --molecule bh3 ch3 nh3 nh3p --rotate
python benchmarks/dlpno_fock.py --molecule bh3 ch3 --level ccsd t0 t1 --rotate
python benchmarks/dlpno_fock.py --molecule bh3 ch3 --complete --rotate --slope \
    --delta 0 1e-12 1e-8 1e-7 .05
python benchmarks/dlpno_fock.py --molecule bh3 --basis sto-3g --level ccsd t0 t1 \
    --complete --slope --rotate
python benchmarks/dlpno_fock.py --molecule ch3 --level ccsd t0 t1 \
    --complete --slope --rotate
python -m pytest -q tests/test_dlpno_fock_frame.py tests/test_dlpno_degenerate.py \
    tests/test_dlpno_coarse_projections.py
```

To compare an old checkout, export the package into a scratch directory
and run the same script with only that tree on `PYTHONPATH`. The normally
truncated CH₃ (T) run can stop at the older triplet-selection guard.
Run the other comparisons as separate invocations.

```bash
old=$(mktemp -d "${SCRATCH:-/tmp}/fock.XXXXXXXX")
git archive fc1c542 electrolites | tar -xf - -C "$old"
PYTHONPATH="$old" python benchmarks/dlpno_fock.py --molecule bh3 ch3 \
    --complete --rotate --slope --delta 0 1e-12 1e-8 1e-7 .05
```

On a CUDA compute node, leave both devices visible for the multi-device
tests. Single-device profiles set their own device count where required.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python benchmarks/dlpno_fock.py --gpu --molecule bh3 ch3 \
    --complete --rotate --slope --delta 0 1e-7 .05
python -m pytest -q tests/test_dlpno_{parallel_local_gpu,pno_batch_gpu,tno_batch_gpu}.py \
    tests/test_dlpno_{resident_subspaces_gpu,open_triples_sources,open_local}.py
```

## Limits

* Fixed local selections and converged SCF, localization and amplitude
  roots remain necessary. A rank or domain change can make gradients of
  displaced energies incomparable. A singular physical excitation
  denominator or a localization null mode requires separate treatment.
* This patch follows the existing spin-orbital energy model. It adds no
  open-shell approximation or assumption about ORCA's choices of SOMO
  domains and thresholds.
* The separate distant-pair dipole estimator uses its own orbital
  response. The near-pair checks do not validate that estimator at a
  degenerate virtual Fock matrix.

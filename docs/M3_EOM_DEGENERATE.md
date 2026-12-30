# Gradients at isolated EOM-CCSD degeneracies

`electrolites.eom_degenerate.kernel` computes the full matrix of analytic
nuclear derivatives in a degenerate subspace. Its normalized trace
gives the mean gradient. Contracting all elements with a displacement gives a
small eigenvalue problem for the directional slopes. The existing
single-root gradient functions retain their isolation checks.
For spin-flip states use [ueom_sf_degenerate](M3_UEOM_SF_DEGENERATE.md),
which shares this matrix convention and handles each spin direction separately.

## Example

This pyramidal NH₃ geometry has an orbitally degenerate IP pair at
zero-based indices 1 and 2. Energies are in Eh and gradients in Eh/Bohr.

```python
import numpy as np
from pyscf import cc, gto, scf
from electrolites import eom_degenerate

phi = np.arange(3)*2*np.pi/3
h = [("H", (.94*np.cos(t), .94*np.sin(t), -.38)) for t in phi]
mol = gto.M(atom=[("N", (0, 0, 0)), *h], basis="sto-3g")
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
mc = cc.CCSD(mf).run(conv_tol=1e-13, conv_tol_normt=2e-11, max_cycle=200)
r = eom_degenerate.kernel(mc, [1, 2], "IP")
d = np.array([[0., 0., 0.], [.3, -.6, .2], [.4, .1, -.3], [.1, .4, .2]])
d /= np.linalg.norm(d)
print(r.omega, r.gap, r.condition)
print(r.gradient_matrix.shape)                 # (2, 2, 4, 3)
print(r.mean_gradient)                         # (4, 3)
print(r.slopes(d))                             # [-0.00010668, 0.05807409]
print(r.slopes(d, relative=True))              # [-0.00999755, 0.04818321]
print(r.branch_gradients(d))                   # (2, 4, 3)
```

For this example the total derivative along `d` in one choice of basis is

$$
\begin{pmatrix}
 0.01369910 & -0.02475139 \\
 -0.02475139 & 0.04426831
\end{pmatrix}.
$$

The off-diagonal entries are essential to both slopes. An independent
run may choose different axes inside the pair. The trace and eigenvalues
stay fixed. `slopes` uses the supplied direction without normalization,
returns increasing real slopes, and assigns no persistent labels.
`branch_gradients` gives the limiting Cartesian gradients along that
tangent in the same order. It requires distinct slopes. Other approach
directions can select different branches.

Supply consecutive zero-based indices of the **entire** isolated
multiplet. The center energy is `energy = reference_energy + omega`,
including for EA. The `relative` quantities differentiate `omega`.
For a real one-body perturbation use `dm1_matrix` or
`difference_dm1_matrix` in full MO coordinates. These relaxed responses
are symmetric in the two orbital indices. They do not encode an
unsymmetrized transition density. RHF has one spin-summed block and
open shells have an additional spin axis after the two state indices.

| Sector | Options | Meaning |
|---|---|---|
| IP, EA | `spin=None`, `"alpha"` or `"beta"` | Net removed or attached spin on an unrestricted reference |
| EE | `spin=None` | RHF singlets or spin-conserving unrestricted states |
| CVS-IP, CVS-EE | `core=0`, sequence or spin mapping | [Active core columns and hole projection](M3_CVS_GRAD.md) |

RHF and UHF references use molecular PySCF CCSD/UCCSD on CPU
(conventional or density fitted), or Electrolites DFCCSD/DFUCCSD on
GPU. The latter also supports high-spin ROHF. Keep occupied columns
first. Frozen occupied cores are supported subject to the underlying
[charged](M3_EOM_CHARGED_GRAD.md) and [CVS](M3_CVS_GRAD.md) restrictions.
Use converged real references in vacuum. The procedure assumes
differentiability of the HF and CC equations and of any chosen projector.

## Matrix derivative

For an isolated semisimple eigenvalue of multiplicity $m$ write
$J R = R\omega$, $L J = \omega L$, $L R=I_m$, with $R$ a matrix of
columns and $L$ a matrix of rows. The result stores both sets of
vectors as rows in Euclidean packed coordinates. This includes the
appropriate conversion for the restricted EE Lambda metric.

The derivative matrix for Cartesian coordinate $a$ is

$$
 G_a = (\partial_a E_{\rm CC}) I_m + L (\mathrm d_a J) R .
$$

Here $\mathrm d_a J$ includes the ground-state amplitude and orbital
response. For CVS use the projected operator, including the response of
its selected occupied space and the full singles action in the
[CC source](M3_CVS_GRAD.md). For each **ordered** pair the adjoint
solver differentiates $E_{\rm CC}+L_i J R_j$. Its source uses the ket
eigenvalue even when $L_i R_j=0$. A common CC response, solved once, is
subtracted from every off-diagonal entry. The relaxed density has
trace $(N+\Delta N)\delta_{ij}$, with $\Delta N=-1,1,0$ for IP, EA and
EE. The density energy check uses $E_{\rm corr}+\omega\delta_{ij}$
before this subtraction. All quantities are evaluated at one geometry.

Couplings to the complementary eigenspace enter at second order.
The first-order eigenvalues along $d$ are those of
$B=\sum_a d_a G_a$. See [Kjønstad et al., Eqs. 27–33](https://arxiv.org/pdf/1708.01252).
With a real nonsingular input `basis=S`, the response is recomputed
using $RS$ and $S^{-1}L$. Consequently $G_a$ transforms as
$S^{-1}G_a S$. Symmetrizing the state indices would break this law.
For a simple directional eigenvalue with duals $l_k r_k=1$, the
limiting gradient is $l_k G_a r_k$. The derivative of the mean energy
is $\operatorname{tr}(G_a)/m$ even for directions that leave a tie.

## First-order splitting of two states

For two states the ordered derivative matrices determine the local **branching plane**
without taking a finite difference or choosing adiabatic labels. For
$A=G_{11}-G_{22}$, $B=G_{12}$ and $C=G_{21}$, the two-state discriminant
gives the squared first-order energy gap along any Cartesian tangent $d$,

$$
 (\Delta E^{(1)})^2=(A\cdot d)^2+4(B\cdot d)(C\cdot d)
 =d^\mathsf{T} Q d,\quad
 Q= A A^\mathsf{T}+(B+C)(B+C)^\mathsf{T}-(B-C)(B-C)^\mathsf{T}.
$$

This uses [Kjønstad et al., Eqs. 34–39](https://arxiv.org/pdf/1708.01252#page=6).
Adding the reference gradient to both diagonals cancels. A simultaneous
similarity transformation of the response blocks preserves $Q$ even if
$B$ and $C$ differ. A thin QR of the three Cartesian vectors reduces the
problem to a signed matrix of size at most three, with linear storage in
the atom count.

```python
weights, axes = r.squared_gap_modes()
components = np.einsum('kax,ax->k', axes, d)
gap_squared = np.sum(weights * components**2)

# Only when there are exactly two positive modes and no negative mode
gap_slopes, plane = r.branching_plane()
projection = np.einsum('kax,ax->k', plane, d)
gap = np.linalg.norm(gap_slopes * projection)
tangent = d - np.einsum('k,kax->ax', projection, plane)
```

The axes are orthonormal in **unweighted** Cartesian coordinates with
shape `(nmode, natm, 3)`. Signed weights in (Eh/bohr)² are ordered from
largest to smallest. A negative mode implies complex first-order energies
along that axis. `branching_plane` rejects it and rejects fewer than two
independent modes. Its two slopes are square roots in Eh/bohr. When they
coincide, compare projectors onto the plane because the individual axes
can rotate. Both routines discard weights at or below the largest of
`atol=1e-16`, `rtol=1e-8` times the largest absolute weight and the
numerical noise estimate $64\epsilon \Vert [A,B+C,B-C]\Vert_F^2$.
This is a local first-order analysis. A zero linear splitting gives no
information on higher orders or the possible defectiveness of the
Jacobian away from the center.

Tests cover a negative direction, rank zero and one, changes of state
basis in five NH₃ sectors including both CVS projections, and an
[independent two-electron check](M3_UEOM_SF_DEGENERATE.md#two-electron-limit).

## Numerical safeguards and cost

The solver assembles the complete active Jacobian from batched right
actions after any spin or core selection. The dense spectrum checks
multiplicity on both sides of the requested indices, including at
a window boundary. SVD of $J-\omega I$ supplies independent left and
right null bases, avoiding dependence on arbitrary eigensolver vectors
inside a tie. Both physical actions are then checked. The reported
`condition` is the reciprocal of the smallest singular value of the
overlap of the two orthonormal null bases in packed coordinates.

* The maximum imaginary part of selected eigenvalues is $10^{-11}$ Eh.
  The permitted spread is $10^{-9}$ Eh. An external root within
  $10^{-7}$ Eh in real part causes rejection.
* Exactly $m$ singular values must be at most $10^{-9}$ Eh and the
  next one, if present, at least $10^{-8}$ Eh. Reject projector norms
  above $10^5$ and residual norms above $10^{-8}$ Eh. CVS residuals
  are measured inside the projection.
* A user basis must have singular values between $10^{-4}$ and $10^4$
  and condition number at most $10^4$. Complex or ill-conditioned
  directional solutions are rejected. Scalar tangents within numerical
  tolerance give equal slopes.
* For retained dimension $n$, the direct solve uses $O(n^2)$ host
  storage and $O(n^3)$ dense algebra, with a workspace estimate checked
  against `mc.max_memory`. The response uses $m^2+1$ adjoint calculations.
  On GPU the operator and analytic response use device contractions.
  The dense spectrum and null spaces are computed on the host.

This targets small to moderate isolated multiplets. Defective crossings,
spin-flip EE, nonadiabatic couplings and transport through a sequence of
degeneracies remain outside its scope.

## Independent controls

The [energy driver](../benchmarks/eom_degenerate.py) builds separate
PySCF right matrices from unpacked masks for STO-3G. It uses one-sided
Davidson with residuals below $10^{-10}$ for frozen-core cc-pVDZ
NH₃ (388 IP and 2,328 EA components). The
[archive](../benchmarks/data/eom_degenerate) contains 81 geometries,
one center and eight distortions for each of nine combinations of
molecule, method and basis. Each multiplet is checked for a single-H
displacement and an oblique distortion. For the independent energy
checks only, reverse the order of the split energies on the negative
side to pair branches with the same slope. For $h=0.001$ Bohr,
extrapolate the central differences as $(4D_h-D_{2h})/3$.

| Reference | Multiplets | Max slope error at $2h$ | At $h$ | Extrapolated |
|---|---:|---:|---:|---:|
| CPU STO-3G, conventional and fitted | 20 | 5.03e-5 | 1.26e-5 | 7.23e-9 |
| A100 STO-3G, fitted | 13 | 5.03e-5 | 1.26e-5 | 7.23e-9 |
| CPU cc-pVDZ, conventional and fitted | 4 | 8.16e-7 | 2.04e-7 | 3.53e-10 |
| A100 cc-pVDZ, fitted | 2 | 8.16e-7 | 2.04e-7 | 2.34e-10 |

Errors are maxima over total and relative slopes, in Eh/Bohr.
NH₃ covers IP, EA, EE, CVS-IP and CVS-EE pairs. CH₄ supplies threefold
IP and EA clusters, including rejection of either incomplete pair.
The CH₃ radical covers beta IP, alpha EA and EE with UHF and high-spin
ROHF. The correlation fit is cc-pVDZ-RI. ROHF additionally uses a
cc-pVDZ-JKFIT SCF with independent semicanonicalization at each point.

The [element-wise check](../benchmarks/eom_degenerate_matrix.py)
avoids any sorting of displaced states. It uses the polar factors of
cross-geometry MO overlaps to transport each occupied and virtual
tensor index. For CVS it keeps the core separate. With this
invertible map $U(q)$, differentiate

$$
 L(0) U(q)^{-1} J(q) U(q) R(0).
$$

The transport derivative is a commutator whose restriction to the
degenerate space vanishes. The check recomputes the analytic response
in an asymmetric basis, then verifies all entries of the total and
relative matrices. It also applies an electronic field
$\lambda(0.6x-0.8y)$ with $h=0.0002$ a.u. to test the relaxed densities.

Across the ten conventional STO-3G multiplets, the largest
extrapolated element errors were below $2.1\times10^{-9}$ Eh/Bohr
and $1.3\times10^{-8}$ a.u. Changing the SVD basis can change
entry-wise errors. In one such basis, transposing the CH₃ EA state
indices changed a nuclear derivative by 0.170 Eh/Bohr.

The [CPU/GPU matrix comparison](../tests/test_eom_degenerate_gpu.py)
repeats eight fitted multiplets of NH₃ (RHF) and CH₃ (UHF) at identical
orbitals, applying a nonorthogonal basis change on the A100. Aligning
the two bases with $T=L_{\rm CPU}R_{\rm GPU}$ gives maximum differences
of $1.81\times10^{-10}$ Eh/Bohr in $T^{-1}G_{\rm CPU}T-G_{\rm GPU}$
and $1.34\times10^{-10}$ in the corresponding MO density matrices.

## ORCA 7 comparison and output caveat

The [ORCA driver](../benchmarks/eom_degenerate_orca.py) uses the NH₃
example above and the oblique tangent `d`. Its
[24 calculations](../benchmarks/data/eom_degenerate_orca7.json) use
ORCA 7.0.0, all-electron RHF/STO-3G and no symmetry reduction. At each
of $q=\pm 0.002,\pm 0.004$ Bohr request three states and select
`IRoot` 2 and 3 in separate jobs. The two branches split on both sides
of the degeneracy. The comparison pairs them by reversing energy order
on the negative side. The split geometry removes any need to pick
arbitrary eigenvectors inside the degeneracy in the external code.

MDCI IP and EA use the final total energy after checking it against
the requested printed root and ground-state CCSD energy. The
[EE calculations use AUTOCI](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
and require matching left and right energies, the requested
`Current IROOT`, converged Z equations and an analytic gradient. The
table reports errors in Eh/Bohr. Slope errors cover both total and
relative energies. For EE gradients, average the two opposite-side
gradients of the same branch before extrapolating. The last row covers
all 24 Cartesian components of the two limiting gradients.

| Comparison | At 0.004 Bohr | At 0.002 Bohr | Extrapolated |
|---|---:|---:|---:|
| IP slopes | 7.01e-7 | 1.80e-7 | 6.93e-8 |
| EA slopes | 1.32e-6 | 5.13e-7 | 2.89e-7 |
| EE slopes | 4.03e-6 | 9.00e-7 | 1.44e-7 |
| EE limiting gradients | 7.48e-5 | 1.88e-5 | 9.38e-9 |

**The AUTOCI energy and gradient in the same `.engrad` file refer to
different states in these runs.** For all eight EE jobs,
the energy in `calc.engrad`, `FinalEnergy` in `calc.property.txt`
and the output footer `FINAL SINGLE POINT ENERGY` agreed within
$3\times10^{-13}$ Eh and matched state 1 to within
$5\times10^{-10}$ Eh. These energies differed from the differentiated
state by 0.0542–0.0552 Eh. At $q=+0.002$ Bohr the two outputs give

| Current IROOT | Requested state total, Eh | State 1 total, Eh | Final footer, Eh |
|---:|---:|---:|---:|
| 2 | −54.935672924 | −54.990106958 | −54.990106958017 |
| 3 | −54.935254624 | −54.990106958 | −54.990106958017 |

The independently differentiated first EE state gives a slope of
+0.0581956264 Eh/Bohr. Differentiating either set of `.engrad`
energies gives +0.0581956267. The **gradients** in those files agree
with the printed gradients to within $5\times10^{-10}$ Eh/Bohr and
give two different limiting slopes, −0.05295827 and +0.15548177
Eh/Bohr, consistent with the subspace matrices. The driver therefore
uses the per-state totals in the right-hand EE results and the
`.engrad` gradients after checking the selected root. An optimizer
using both fields of these `.engrad` files directly would combine
different surfaces. These controls establish an output mismatch for
the stated AUTOCI jobs and support the state-specific gradients.

## Reproduction

Run from a checkout with `PYTHONPATH=.`. Large temporary files, including
ORCA outputs, should be placed on scratch. The default checks read the
committed small archives.

```sh
python -m pytest -q tests/test_eom_degenerate.py
python -m benchmarks.eom_degenerate
python -m benchmarks.eom_degenerate nh3_df ch3_df ch4_df nh3_dz_df
python -m benchmarks.eom_degenerate_matrix
python -m benchmarks.eom_degenerate_matrix --fields
python -m benchmarks.eom_degenerate_orca
python -m benchmarks.eom_degenerate --gpu
python tests/test_eom_degenerate_gpu.py

python -m benchmarks.eom_degenerate --generate "$SCRATCH/eom-points" --jobs 4
python -m benchmarks.eom_degenerate --archive "$SCRATCH/eom-points"
python -m benchmarks.eom_degenerate_orca --generate "$SCRATCH/eom-orca" --orca "$ORCA_PATH/orca" --jobs 4
python -m benchmarks.eom_degenerate_orca --extract "$SCRATCH/eom-orca" > "$SCRATCH/eom-orca.json"
```

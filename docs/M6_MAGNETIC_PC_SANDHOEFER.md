# Magnetic picture change and the ORCA 7.0.0 rotation test

The [production operator](M6_MAGNETIC_PC.md) uses the two adjoint blocks
of the nuclear magnetic perturbation. This audit checks that choice against
the original paper, direct Pauli integrals and 19 new ORCA 7.0.0 inputs.
It isolates two effects.

* The DKH spin-dipole difference on NH₂ and PH₂ is almost entirely reproduced
  by exchanging the bra and ket of the traceless magnetic block before
  decoupling. The isotropic term and the X2C controls favor the original
  order.
* On a noncoplanar one-electron control, the symmetric HFC matrices printed
  by ORCA with DKH or X2C fail a rigid rotation test. This observation
  requires only the ORCA output. A choice of off-diagonal components can
  reproduce the effect numerically.

Both diagnostic operations are confined to the [benchmark](../benchmarks/magnetic_pc_sandhoefer.py).
The results apply to the spin contribution requested by `aiso, adip` with
`OneCenter false`. They establish no cause in the ORCA source, no behavior
for other versions and no conclusion about a complete EPR response including
orbital and gauge contributions.

The separate [DKH orbital contribution](M6_DKH_HFC.md) covers the
`aorb` request. It checks B5 against A5, tests B12 by a mixed derivative
and distinguishes the direct term from the SOC-induced orbital response.

The [neutral-molecule check](M6_MAGNETIC_PC_ORIENTATIONS.md) uses 112
further ORCA 7.0.0 calculations on sextet FeF₃ and doublet PHF. Six
permutations separate the component selection effect from the DKH
spin-dipole difference, with an independent prediction at a seventh
orientation.

## A rotation check independent of Electrolites

Use one electron and four noncoplanar nuclei. The first model is HeH₃⁴⁺,
with three primitive s, two p and one d shell on He and two s and one p
shell on each H. To amplify small relativistic terms, multiply the charges
by three, the exponents by nine and divide all distances by three. This
gives CLi₃¹⁴⁺. The models are deliberately compact diagnostic subspaces.
No chemical stability is assumed. The one-electron state can be determined
by a single generalized Hermitian eigenproblem.

Compare the carbon matrices for the original coordinates and two proper
rotations $R$, applied to coordinate columns. With $A$ in the printed
Cartesian frame, the test statistic is $\max_{ij}|A(Rx)-RA(x)R^\mathsf T|_{ij}$.
The matrices below operate on all three spatial components.

$$
 R_1(x,y,z)^\mathsf T=(y,z,x)^\mathsf T,\qquad
 R_2=\frac{1}{15}
 \begin{pmatrix}-10&2&11\\10&-5&10\\5&14&2\end{pmatrix}.
$$

All values are in bohr⁻³ after division by the input prefactor
`PPP=1000000`. An output step of 0.0001 MHz is $10^{-10}$ in these units.
For the cyclic permutation the two-output rounding bound is one such step.
The new [reference data](../benchmarks/data/magnetic_pc_sandhoefer_orca7.json)
contain all six independent elements, arranged as xx, xy, xz, yy, yz, zz.

| Method | ORCA, cyclic | ORCA, general | Electrolites, larger of the two |
|---|---:|---:|---:|
| NR | 0 | 7.02e−11 | 3.58e−12 |
| DKH1 | 9.96e−6 | 1.27e−5 | 1.93e−12 |
| DKH2 | 6.59e−6 | 7.46e−6 | 1.82e−12 |
| X2C, order 2 | 1.11e−5 | 4.58e−6 | 5.80e−12 |

For a check by hand, ORCA DKH2 prints $A_{zx}=-0.6036763531$ in the
original orientation and $A_{yz}=-0.6036697604$ after the cyclic permutation.
These are the same component in the two frames. The difference is 65,927
output steps. Both total energies print as 138.225792531869 Eh and all
three diagonals permute as expected. An axis permutation exactly reorders
the decimal coordinates, avoiding uncertainties from angle rounding.
This evidence suggests a problem with the reported relativistic spin
tensor. It cannot distinguish a problem in the property calculation from
one in the construction of the printed symmetric matrix.

## Checking the paper

[Sandhoefer, Kossmann and Neese, J. Chem. Phys. **138**, 104102 (2013)](https://doi.org/10.1063/1.4792362)
give both free-particle and field-dependent FW constructions in Table I
(p. 104102-4). The text on p. 104102-7 selects the momentum-based fpFW
construction for the subsequent calculations. We use the fpFW branch
in Appendices A.1 and B.1 (pp. 104102-9 to 104102-12), keeping the
one-electron spin term of B3. B12, the spin-orbit and orbital response
terms of B2 and B4, and the divergent field-dependent branch are outside
the comparison. The examples use UHF densities, so they test operator
ordering separately from the paper's orbital-optimized MP2 treatment.

### Two different transposes

Write $\tau$ for electron spin and $\kappa$ for nuclear spin. Electrolites
stores these in that order, while the paper labels the component
$\kappa\tau$. In what follows $t$ transposes **only the two orbital indices**
of a fixed component. For a point dipole suppress the common constants,
set $\mathbf f=\mathbf r/r^3$, $\mathbf p=-i\nabla$ and define

$$
 M_{\tau\kappa,ij}=
 \langle i|f_\tau\partial_\kappa-
 \delta_{\tau\kappa}\mathbf f\cdot\nabla|j\rangle.
$$

The vector potential in A3 and the Pauli product in A4 place the derivative
on the ket in the upper-to-lower block and give $M^t$ in the reverse
block. This is checked using the spin channels of libcint `int1e_sa01sp`
directly, independently of the production combination of differentiated
Coulomb integrals. The negative of the first three channels after swapping
the spin axes gives $M$. The AO transpose is still absent at this step.

A8 and B10 give the field $F=\mathrm{FC}\,\delta+\mathrm{DIP}=M+M^t$
with the contact distribution included. The AXP definition immediately
after B10 gives $X=-M$ since $(-i)(-i)=-1$. Interchanging the two spin
directions would change the Cartesian antisymmetric part alone. The
AO exchange $M\mapsto M^t$ can also change the symmetric part once
different momentum factors act on the two sides.

### Comparing A4 with the printed B11

In the kinetic eigenbasis use $P=\sqrt{2T}$, $E=c\sqrt{c^2+P^2}$,
$a=\sqrt{(E+c^2)/(2E)}$ and $b=ca/(E+c^2)$ from the transformation
preceding A4. At order one the direct perturbation gives

$$
 D(M)=2c(a M b+b M^t a).
$$

For the separate reading of Table I and B11, use $a,b$ for $A_p,B_p$,
the definitions $F,X$ above and a common normalization $2c$ so the bare
limit is $F$ on both paths. The first line of B11 then gives

$$
 L=2c\{b(F+2X)a-2aXb\},\qquad
 \frac{L+L^t}{2}=\frac32 D(M)-\frac12 D(M^t).
$$

The second identity follows by substitution and is checked element by
element. It matters even for a real symmetric density that removes the
skew part of $L$. Thus this literal reading, with the stated momentum
and normalization conventions, gives a third answer whenever the two
orders differ. It cannot justify changing the production order to match
the reported DKH numbers. The comparison is sensitive to relative
factors inside the bracket. In particular the pair $(M^t,M)$ in the
direct expression equals $(F+X,-X)$ in this notation.

At order two the independent check constructs both columns of the free
FW rotation explicitly, $U_+=(a,Pb)^\mathsf T$ and
$U_-=(-Pb,a)^\mathsf T$. With $W=\mathbf p\cdot V\mathbf p$,
the electric perturbation has diagonal blocks $V,P^{-1}WP^{-1}$.
The magnetic perturbation has off-diagonal blocks $2c M P^{-1}$ and its
adjoint. Project each between $U_+$ and $U_-$ to give $V_{+-}$ and
$A_{+-}$. For real matrices define

$$
 K(L,R)_{pq}=\frac12\sum_r L_{pr} R_{qr}
 \left(\frac{1}{E_p+E_r}+\frac{1}{E_q+E_r}\right).
$$

The mixed contribution from A4 is
$K(A_{+-},V_{+-})+K(V_{+-},A_{+-})$. This keeps both orders of the
electric and magnetic perturbations. For the separate B11 column we
evaluate $2c[K(O_1,O_0)+K(O_0,O_2)]$ using B7 and B9. This follows the
printed $qr$ on the second factor of each product in B11 and the minus
sign before the $1/p$ term of $O_2$ in B9. A6 instead has the second
block with a positive $1/p$ bracket. The numerical column specifies
one reading of the displayed equations and makes no claim about the
authors' program. The order-one check is independent of these details.

The X2C control diagonalizes the electric Dirac matrix and uses the
left polar decomposition $C_{L+}=R U$. For order two it differentiates
the polar factor by solving $R\Omega+\Omega R=dC_{L+}U^t-UdC_{L+}^t$.
The production X2C code uses the derivative of the small-to-large
component ratio. All nine operators agree on the one-electron controls.

## Molecular comparisons

These calculations reuse the [44-case reference set](M6_MAGNETIC_PC.md#orca-700-comparisons).
The error is the maximum over the symmetric traceless Cartesian components
against ORCA. All columns use the same density and electric Hamiltonian.
The B11 column is limited to point dipoles and DKH. The Gaussian tests
use matched charge and magnetization distributions.

| Site and operator | Direct | AO-exchanged SD | B11 reading |
|---|---:|---:|---:|
| NH₂, DKH1 | 3.3325e−4 | 2.51e−8 | 4.9986e−4 |
| NH₂, DKH2 density, order 1 | 3.3327e−4 | 2.52e−8 | 4.9990e−4 |
| NH₂, DKH2 | 2.2343e−4 | 2.98e−8 | 3.3433e−4 |
| PH₂, DKH1 | 5.4138e−3 | 1.70e−7 | 8.1208e−3 |
| PH₂, DKH2 | 3.6284e−3 | 8.39e−8 | 3.9526e−3 |
| PH₂, DKH2 Gaussian | 3.6284e−3 | 1.23e−7 | — |
| PH₂, X2C order 1 | 3.48e−7 | 3.6380e−3 | — |
| PH₂, X2C order 2 | 3.66e−7 | 4.0229e−3 | — |

Exchanging the isotropic block as well would increase the PH₂ DKH1 trace
error divided by three from $3.87\times10^{-7}$ to $0.2701$ bohr⁻³.
The effect is specific to the traceless part. The near-identical first
two rows also separate operator order from the SCF density.

## A predictive test of the printed components

For HeH₃⁴⁺, a residual remains in the off-diagonal components after
the AO order is selected. Its magnitude tracks half the difference of
the two Cartesian orders, suggesting that individual elements might have
been mirrored. We tested the following rule on CLi₃¹⁴⁺ without adjusting
it for any of the three orientations.

1. For DKH use the AO-exchanged tensor with its isotropic part replaced
   by the direct trace divided by three. For X2C use the direct tensor.
2. Retain the diagonal. Fill the printed $(xy,xz,yz)$ entries from
   $(xy,zx,zy)$ for DKH and $(yx,zx,zy)$ for X2C. Copy them to the other
   triangle.

The largest discrepancy over the three carbon orientations is
$7.37\times10^{-11}$ for DKH1, $7.97\times10^{-11}$ for DKH2 and
$1.09\times10^{-9}$ for X2C2, quoted as upper bounds. The last is
comparable to the nonrelativistic between-program discrepancy. The
selection rule depends on the axes, precisely the behavior tested above.
The solver keeps the full answer. The symmetric part is computed by
averaging the two Cartesian orders and the antisymmetric part remains
available separately.

## Reproduction

```sh
python -m pytest -q tests/test_magnetic_pc_sandhoefer.py tests/test_magnetic_pc.py
python -m benchmarks.magnetic_pc_sandhoefer
cases="$SCRATCH/pc-sandhoefer"
python -m benchmarks.magnetic_pc_sandhoefer --inputs "$cases"
# In a compute allocation with ORCA 7.0.0 on PATH
for path in "$cases"/*/calc.inp; do
    (cd "$(dirname "$path")" && orca calc.inp > calc.out) || exit 1
done
# Inspect the outputs before replacing the archive
python -m benchmarks.magnetic_pc_sandhoefer --collect "$cases"
```

The collector checks the echoed input, version, nucleus, prefactor, energy,
number and symmetry of tensors and normal termination. Raw ORCA outputs
and the supplied journal PDF are excluded from the repository.

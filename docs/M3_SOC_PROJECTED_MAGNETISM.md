# Magnetic properties of projected open-shell TDA states

Select `magnetic=True` in the [spin-projected TDA](M3_SOC_PROJECTION.md)
calculation to retain orbital, spin and linear momentum operators for
the full set of magnetic sublevels. This option provides finite-field
magnetization, differential susceptibility, fixed-powder averages,
Kramers-pair principal g values and an effective spin Hamiltonian on
an isolated parent. Ordinary `space.project(...)` keeps its previous
cost and result type. The spin-screened `space.mix(...)` does not
provide these projected operators.

## Example

```python
from pyscf import gto, scf
from electrolites import soc_response

mol = gto.M(atom="C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174",
            basis="sto-3g", spin=2, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
space = soc_response.multiplet_space(mf)  # use mf.to_gpu() for CUDA
out = space.project(states=[1, 2], lower=[2, 3], higher=1,
                    energy_model="projected_hf", magnetic=True)
print(out.roots, out.weights[:, :3])
fit = out.spin_hamiltonian(parent=0, first=0)
print(fit.principal_g, fit.g_axes, fit.min_weight, fit.g_residual)
print(fit.zfs.D_cm, fit.zfs.E_cm, fit.zfs.axes, fit.zfs.residual_cm)

r = out.magnetic_response(4., field=[0., 0., 7.])
print(r.moment_mu_b, r.susceptibility_cm3_mol)
sweep = out.field_scan([2., 4., 77.], [[0., 0., 0.], [1., 2., 3.]])
powder = out.powder_response([2., 4.], [0., 1., 7.], order=11)
print(powder.moment_mu_b)
```

`soc_response.projected_multiplets(mf, ..., magnetic=True)` is the
single-call equivalent. The result is a `soc_magnetism.MagneticMultiplets`
object and retains the original projected spectra and diagnostics.
Only the selected electronic states enter the magnetic calculation.
Check [projection weights and space completeness](M3_SOC_PROJECTION.md#orthogonality-state-labels-and-energy-zeros)
before interpreting a magnetic observable. This minimal basis is for
independent numerical tests.

## Operator conventions

Write $O$ for one common gauge origin in bohr, by default the center
of nuclear charge in `out.origin`. The dimensionless Zeeman operator
and field-dependent Hamiltonian are

$$
\mathbf A(O)=\mathbf L(O)+g_e\mathbf S,\qquad
H(\mathbf B)=H_0+\mu_B\,\mathbf B\cdot\mathbf A(O).
$$

The electronic moment has the **negative** sign
$-\mu_B\langle\mathbf A\rangle$. See
[Chibotaru and Ungur, Eqs. 1–4](https://ungur.org/assets/publications/2012/Chibotaru_JCP_2012.pdf)
and [Cebreiro-Gallardo and Casanova, Eqs. 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12243091/).
$g_e$ is PySCF's positive free-electron value 2.00231930436182.
The SOC Hamiltonian $H_0$ uses the selected spin-free energy model
and the specified SOMF prescription. In `energy_model="tda"` the
unprojected TDA energies are assigned to the symmetrically
orthogonalized projected basis. Only conventional UHF supports
`energy_model="projected_hf"`, which diagonalizes the physical
spin-independent Hamiltonian on that basis. Neither model optimizes
orbitals in a magnetic field.

`orbital`, `momentum` and `spin` have shape `(3, nlevel, nlevel)`
in Cartesian, bra, ket order in the **unmixed** basis. The matrices
are Hermitian and use atomic units. Total orbital angular momentum
$\sum_i(\mathbf r_i-O)\times\mathbf p_i$ and total linear momentum
$\mathbf P=\sum_i\mathbf p_i$ are spin scalars. They enter the same
one-angle quadrature as E1 with the same Gram transformation on
both sides. They conserve $S,M$. Their AO matrices use
`-1j * int1e_cg_irxp` and `+1j * int1e_ipovlp`. The latter integral
differentiates the bra. The projected reference is real, so neither
operator has a determinant expectation to restore. Total spin uses
the exact spin-$S$ generators in descending $M$ order in each
orthonormal root block.

`angular_momentum(origin)` returns the unmixed orbital operator and
`zeeman(origin)` returns $\mathbf A$ in the **mixed zero-field**
eigenbasis. Translating the origin by $\delta$ uses

$$
\mathbf L(O+\delta)=\mathbf L(O)-\delta\times\mathbf P.
$$

Provide an absolute real three-vector in bohr, or leave `origin=None`.
Changing the origin relative to a molecule can affect g values and
susceptibilities in this finite representation. Translating the molecule
and the origin together preserves the operator. The tests also rotate
the molecule and field together. There are no London orbitals, gauge
response terms, diamagnetic $B^2$ operator, self-consistent orbital
response, relativistic mass corrections, nuclear moments or
picture-change corrections. SOMF may include mean-field two-electron
SOC. The method omits the explicit two-electron spin–orbit transition
operator and field-dependent two-electron gauge corrections. The
[direct dipolar spin–spin interaction](M3_SOC_PROJECTED_SSC.md) is
available separately with `spin_spin="full"` or `spin_spin="same_spin"`.

## Finite-temperature response

`magnetic_response(T, field, origin)` follows the [CAS QDPT](M2_CAS_QDPT.md)
convention. Temperature must be positive in K. The three field
components use tesla. Subtract the **lowest mixed energy at zero
field** before diagonalizing. The returned `qdpt.MagneticResponse`
contains finite-field `levels_eh`, `populations` and `free_energy_eh`,
the vector `moment_mu_b` in Bohr magnetons per molecule and the
differential tensor `susceptibility_cm3_mol` in cgs cm³/mol.
`isotropic_cm3_mol` is one third of the trace. Every magnetic state,
including optically dark states, contributes its own Boltzmann
weight. Do not multiply these weights by a second spin degeneracy.

For eigenvalues $\epsilon_i$ at the requested field write
$\tau=k_BT$ and normalize $p_i=\exp[-(\epsilon_i-\epsilon_0)/\tau]/Z'$.
Then $F=\epsilon_0-\tau\ln Z'$ and
$M_a/\mu_B=-\sum_i p_i(A_a)_{ii}$ in that field eigenbasis.
Write $\delta A_a=A_a-\langle A_a\rangle I$ and set

$$
x_{ij}=\frac{|\epsilon_i-\epsilon_j|}{\tau},\qquad
w_{ij}=\max(p_i,p_j)\frac{1-e^{-x_{ij}}}{x_{ij}}.
$$

The quotient is one at zero and uses `expm1` otherwise.
The isothermal derivative in Bohr magnetons per tesla is

$$
\frac{\partial (M_a/\mu_B)}{\partial B_b}
=\frac{\mu_B}{\tau}\,
 \mathrm{Re}\sum_{ij}w_{ij}(\delta A_a)_{ij}(\delta A_b)_{ji},
$$

where the right-hand $\mu_B$ is in Eh/T. Multiply this derivative
by $0.1 N_A\mu_B$ with $\mu_B$ in J/T for the cgs molar result.
The centering is applied before summation to reduce cancellation
near saturation. All matrix elements within a degenerate block
retain their weight. Interlevel mixing supplies the finite-space
Van Vleck contribution, even when the diagonal moments vanish.
See [García-Palacios, Gong and Luis, Eqs. 2.13–2.18](https://arxiv.org/pdf/0907.3181).
At very low temperatures check that numerical energy uncertainties
are small compared with $k_BT$.

`field_scan(temperatures, fields)` takes a 1-D array of temperatures
and an `(nfield, 3)` array of fields. It evaluates their Cartesian
product. `levels_eh` is indexed by field and level. Other observables
start with temperature and field axes. All arrays return to the host.
Each field is diagonalized once for every requested temperature set.
`device="auto"` follows the TDA backend. `device="cpu"` or `"gpu"`
selects the field solver independently. The final zero-field magnetic
operators and small spin-model fits are on the host. CUDA runs the
batched field eigensystems, operator rotations and thermal derivative.
`batch_size` limits the number of fields per batch (default 64).
The calculation also chunks temperature and field arrays according
to the number of magnetic levels. Returned populations still require
$n_T n_B n_{\rm level}$ host elements.

`powder_response(temperatures, fields, order=5)` takes **two vectors**,
the second containing signed scalar fields in tesla. It uses Lebedev
directions $\mathbf n$ with weights summing to one. For each direction,
the electronic ensemble is independently normalized at field $B\mathbf n$.
The returned arrays average $\mathbf n\cdot\mathbf M$ and
$\mathbf n^\mathsf{T}\chi\mathbf n$ over uniformly oriented fixed
molecules. Molecules cannot realign thermally in this model. The powder routine
accumulates weighted directions in blocks, keeping only integrated
moments and derivatives in its result.
`powder_moment(T, B, order)` returns one scalar in Bohr magnetons.
At zero field the powder derivative equals one third of the trace.
At finite field it generally differs from $M/B$. Check convergence in
`order` on anisotropic systems. [Bodenstein et al., section 2.7.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9298407/)
discuss the distinction and Lebedev integration. The present derivative
retains the energy curvature due to state mixing by the linear operator.

## Isolated doublets and spin Hamiltonians

`out.weights[r, j]` is the sum over $M$ of the squared projection
of mixed level `j` onto spin-free root `r`. This is distinct from
the Gram eigenvalues that quantify how much of the input generator
space survives **spin projection**. After projected-HF diagonalization
the roots are newly ordered within each spin. The magnetic methods
index `out.roots` and `out.energies` starting at **zero**, even
though input TDA selectors are one-based.

### Kramers pair

For an odd electron count, `g, axes = out.kramers_g(first=0)` selects
an isolated pair at `first:first+2`. The internal gap must be at
most `tol` (default $10^{-9}$ Eh). The external gaps must exceed it.
The method is independent of any assignment to a spin-free parent.
Subtract the scalar trace from each projected $2\times2$ Zeeman
matrix, giving $A'_a$. The pair metric is
$G_{ab}=2\,\mathrm{Re}\,\mathrm{Tr}(A'_a A'_b)$.
Its eigenvalues are squared principal g values and its eigenvectors
give laboratory axes. The result is invariant under arbitrary
unitary transformations within the pair. A finite field along one
of these axes splits the pair to leading order by
$\mu_B |B| g_{\rm axis}$.

### Parent assignment

`spin_hamiltonian(parent=0, first=0, origin=None)` maps an isolated
window of $2S+1$ consecutive mixed levels onto one spin-free root
with $S>0$. Selecting a degenerate spin-free parent of the same
multiplicity is ambiguous and raises. The window cannot split a
degeneracy or a Kramers pair. `isolation_eh` is the smaller outside
gap or infinity when no other levels are present. A gap above the
numerical tolerance by itself does not justify an effective-spin
description at high fields.

Let $C$ be the square matrix of overlaps, parent $M$ rows and
selected mixed eigenvectors as columns. Its SVD
$C=U\Sigma V^\dagger$ gives the canonical unitary map
$Q=UV^\dagger$. See [Kvaal, Eqs. 24–26](https://arxiv.org/pdf/0808.1831).
`fit.weights` contains the squared singular values. `fit.min_weight`
is the least overlap weight of **any normalized combination** in
the chosen window. The default `min_weight=0.5` rejects low overlap,
including cases where inspecting individual columns would miss a
nearly singular direction. An explicit smaller threshold down to
$10^{-8}$ is available for sensitivity checks. Inspect all these
weights and compare nearby window choices before interpreting a fit.

The zero-field effective Hamiltonian and the three effective Zeeman
operators in the same parent basis are

$$
H_{\rm eff}=Q\,\mathrm{diag}(E-\bar E)\,Q^\dagger,\qquad
A_a^{\rm eff}=Q A_a^{\rm window}Q^\dagger .
$$

The linear spin fit reports

$$
g_{ab}=\mathrm{Re}\,\mathrm{Tr}(A_a^{\rm eff}S_b)
       /\mathrm{Tr}(S_b^2),\qquad
H_Z^{\rm fit}=\mu_B\sum_{ab}B_a g_{ab} S_b.
$$

`fit.g` carries the sign and pseudospin basis fixed by the parent.
`fit.principal_g` contains the nonnegative singular values, in
ascending order. Columns of `fit.g_axes` are right-handed laboratory
axes of $gg^\mathsf{T}$. A repeated value leaves the corresponding
axes undetermined. Principal magnitudes alone cannot fix the sign of
a pseudospin. `fit.zeeman` contains the effective operators before
fitting. `fit.g_residual` is the dimensionless Frobenius norm of the
three unfitted remainders together. For $S\ge3/2$ higher odd ranks
can be important.

For $S\ge1$, `fit.zfs` or `out.zfs(parent, first)` returns the
[QDPT](M2_CAS_QDPT.md) least-squares fit
$H_{\rm eff}\simeq\mathbf S^\mathsf{T}\mathbf D\mathbf S$
with real symmetric traceless $\mathbf D$ in cm⁻¹. The eigenvalues
are ordered by increasing absolute value, with
$D=3D_{zz}/2$ and $E=(D_{xx}-D_{yy})/2$ in those axes.
`tensor_cm` is the laboratory tensor, `axes` has right-handed
principal columns, `D_cm` and `E_cm` give the conventional parameters,
and `residual_cm` is the Frobenius norm of the remainder.
For $S\ge2$ higher even ranks may give a substantial residual. The
fit uses the selected interactions, with SOC alone by default.
Neither the fit nor its restriction
to one parent enters `field_scan`, which uses all selected levels.

## Independent checks

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.soc_magnetism
python -m benchmarks.soc_magnetism --water cpu
python -m benchmarks.soc_magnetism --timing
python -m pytest -q tests/test_soc_magnetism.py tests/test_soc_projection.py
```

The last benchmark mode needs CUDA. `--water gpu` is the analogous
large-basis water-cation check. The small-system determinant reference
uses the [independent polynomial projector](M3_SOC_PROJECTION.md#validation)
and repeated lowering. It evaluates the orbital operator directly
at $(0.72,-0.39,0.81)$ bohr, independent of the momentum translation
formula, and constructs all components of spin explicitly from the
Pauli matrices with AO overlap. It contracts the full four-index
SOMF integral tensor and determinant strings separately from the
production magnetic tensors. At 17 K and $(1.21,-0.70,3.40)$ T it
differentiates the matrix exponential using SciPy `expm_frechet`
without the production Kubo weights.

The triplet example above has 3003 determinants and 16 magnetic
levels in the selected calculation. For doublet H₂O⁺ use STO-3G
with O at the origin and H at $(0,\pm0.759,0.586)$ Å, `states=[1,2,5]`
and `higher=[1,2]`. There are 2002 determinants and 16 selected
magnetic levels. Including the third spin-conserving input root in
the first three lowers the smallest doublet projector weight to
0.347859, so the default TDA assignment raises. The selected
doublet group has minimum weight above 0.998.

The following are maximum absolute CPU discrepancies against the
independent construction, across both molecules and both spin-free
energy models.

| Quantity | Maximum difference |
| --- | ---: |
| Signed spin, orbital, linear momentum or Zeeman element, a.u. | 9.50e−15 |
| Finite-field level, Eh | 1.23e−15 |
| Moment, Bohr magnetons | 3.66e−12 |
| Differential susceptibility, cm³/mol | 3.15e−14 |

Other tests cover the exact uncoupled triplet with a thermally
accessible singlet, the transverse susceptibility of a saturated
spin and a two-singlet Van Vleck limit. Fourth-order finite
differences of the free energy and moment check the field derivatives.
They also test Kramers-pair splitting slopes and arbitrary unitary
rotations, molecular and field rotations, translations, higher-rank
residuals, invalid parent choices, projected PBE0 multicollinear UKS,
and CPU/CUDA parity through 118 magnetic levels.

### State selection and common origin

At STO-3G UHF with `energy_model="projected_hf"` and exact-integral
SOMF, increasing the selected roots changes the results even when
each fit has a high parent weight. “All” includes every available
single in all permitted spin sectors, with explicit `drop_linear=True`.
The origin test translates the common origin by $(1,-2,0.5)$ bohr
while keeping the molecule fixed. The last column gives the maximum
absolute change in a principal g value.

| System | Magnetic levels | Principal g | D in cm⁻¹ | Minimum parent weight | Origin change |
| --- | ---: | --- | ---: | ---: | ---: |
| CH₂ selected | 16 | 2.002319, 2.002444, 2.002460 | 0.005569 | 0.99999969 | 9.35e−6 |
| CH₂ all | 118 | 2.002297, 2.002379, 2.002394 | 0.016044 | 0.99999943 | 9.17e−6 |
| H₂O⁺ selected | 16 | 2.002301, 2.004324, 2.011008 | — | 0.99999432 | 8.91e−4 |
| H₂O⁺ all | 78 | 2.002369, 2.004030, 2.010770 | — | 0.99999443 | 7.68e−4 |

The 16-level CH₂ fit gives $E=5.37334\times10^{-5}$ cm⁻¹. Its
powder moments at 2 K and 7 T are 1.984209719, 1.984209698 and
1.984209698 Bohr magnetons for Lebedev orders 3, 7 and 11.
The 118-level moment at order 11 is 1.984160702. The nearly
threefold change in $D$ with root selection is larger than the
change under switching the 16-level spin-free model from the TDA
assignment ($D=0.005329$ cm⁻¹) to projected HF. The high parent
weight establishes a mapping onto the selected multiplet. It does
not bound errors from a truncated excited-state space.

### H₂O⁺, B3LYP and the native ORCA control

[Table 1 of Cebreiro-Gallardo and Casanova](https://doi.org/10.1021/acs.jctc.5c00514)
compares a state-interaction TDA calculation with CPKS. Use the
[open supporting information, Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC12243091.1/ct5c00514_si_001.pdf)
geometry, O–H 1.1056 Å and H–O–H 109.62°. Place the molecule in the
$yz$ plane with the bisector along $z$. The following table gives
**sorted** principal shifts $1000(g-g_e)$, in parts per thousand,
to remove axis-order ambiguity. These calculations use def2-TZVP
and a common nuclear-charge origin.

| Calculation | Smallest shift | Middle shift | Largest shift |
| --- | ---: | ---: | ---: |
| Published CPKS | −0.2 | 4.2 | 12.6 |
| Native ORCA 7.0.0 EPR CPKS | −0.189 | 4.164 | 12.551 |
| Published SI-TDA | −0.4 | 4.2 | 13.7 |
| Fixed-$M$ benchmark assignment, all 100 generators | 0.013 | 4.318 | 13.671 |
| Spin projection, all 100 generators | −0.015 | 4.573 | 14.194 |
| Spin projection, 29 high-weight generators | −0.046 | 4.575 | 14.334 |

The `--water` benchmark solves UKS `b3lypg` (VWN3), level-3 PySCF
grid, all electrons, no density fitting, positive-$M$ spin-conserving
TDA, exact SOMF and the TDA diagonal energy model. The CPU and
A100 paths use the same orbitals. The total SCF energy was
−75.9893295538 Eh. The reference $\langle S^2\rangle$ was 0.753633,
but among the first 100 roots the maximum was 2.750814.
The fixed-$M$ comparison constructs unrestricted single-excitation
matrix elements independently and **formally assigns all 100 roots
to doublets**. It ignores spin contamination only in that benchmark.
It would fail the production spin screen. The article describes a
similar assumption after Eq. 8, along with a frozen-core treatment
of SOC in a development version of Q-Chem. The full model and
programs differ. The residual discrepancy in the smallest shift of
the fixed-$M$ calculation is about 0.41 parts per thousand. Its
source is not determined by this comparison.

With exactly the same 100 generators, projecting both sides and
orthogonalizing the doublets changes the largest shift by 0.523
parts per thousand. The smallest eigenvalue of the projected
Gram matrix is 0.333433. The 100-root result explicitly uses
`weight_tol=1e-8` to test sensitivity. With the default 0.5 guard
the full group is rejected. As a second diagnostic the benchmark
keeps the 29 inputs with $\langle S^2\rangle<0.85$ and checks the
full projected Gram matrix again. The smallest eigenvalue is then
0.954926. The per-root threshold is specific to this sensitivity
test. No such prefilter is imposed by the API.

The following ORCA 7.0.0 input adapts the EPR control in SI
section 1.3 to the water cation. Run `"$ORCA_PATH/orca" h2op.inp > h2op.out`.

```text
! B3LYP def2-TZVP SOMF(1X) NoSym NoAutoStart
%method
 Functional B3LYP_G
 RI false
end
%scf
 MaxIter 500
 Thresh 1e-12
 TolE 1e-8
end
%eprnmr
 gtensor 1
 ori CenterOfNucCharge
end
* xyz 1 2
 O 0 0 0
 H 0 0.9035466162947 0.6371458798284
 H 0 -0.9035466162947 0.6371458798284
*
```

The serial job returned 0 with SCF total −75.989329480272 Eh and
principal g values 2.0021302, 2.0064835, 2.0148700.
The output identifies a COSJ Coulomb term and one-center exchange
for SOC, with a screened-charge two-electron gauge approximation.
The printed contributions in parts per thousand are

| Term | First | Second | Third |
| --- | ---: | ---: | ---: |
| Relativistic mass | −0.3181 | −0.3181 | −0.3181 |
| Diamagnetic spin–orbit | 0.0722 | 0.1484 | 0.1493 |
| Paramagnetic spin–orbit | 0.0569 | 4.3339 | 12.7195 |

The ORCA total rounds to the published **CPKS** values. That is a
separate response model. The native triplet-reference
[CIS/TDA controls](M3_SOC_MULTIPLETS.md#native-orca-700-controls)
also show why `DoSOC` on the corresponding open-shell inputs cannot
supply a matched projected manifold. No equality to an ORCA
projected TDA magnetic response is asserted.

### Synchronized CPU and A100 scans

Single-thread BLAS and OpenMP, PySCF 2.13.0, GPU4PySCF 1.8.1 and a
shared NVIDIA A100. The timing mode uses the same STO-3G triplet
methylene orbitals in both backends, `energy_model="projected_hf"`
and exact SOMF on the CPU. It excludes SCF and TDA solution.
The timed scans include the finite-field eigensystems, full thermal
response and transfer of all output arrays. Device synchronization
precedes and follows each timed call. Fields sample the Cartesian
cube $[-7,7]^3$ T with a fixed seed and include zero. Temperatures
are 1, 4, 15, 77, 100 and 300 K. Each GPU scan follows a single-point
warmup. Times in seconds below give the ranges from two runs.

| Levels | Fields | CPU single | GPU warm single | CPU scan | GPU first scan | GPU warm scan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4096 | 0.00039–0.00040 | 0.00212–0.00214 | 0.351–0.374 | 0.125–0.145 | 0.111–0.114 |
| 118 | 256 | 0.00612–0.00641 | 0.00612–0.00646 | 1.840–1.887 | 0.094–0.107 | 0.0900–0.0901 |

The maximum CPU–GPU differences over all scans were
$1.28\times10^{-13}$ Eh for levels, $7.06\times10^{-10}$ Bohr
magnetons for moment components and $6.14\times10^{-10}$ cm³/mol
for susceptibility components. On 16 levels the warm GPU projection
cost 0.079 s versus 0.021–0.022 s on CPU. The GPU advantage here is in
repeated evaluations over a field grid. A single small molecular
response can cost less on CPU.

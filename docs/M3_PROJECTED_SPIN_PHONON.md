# Spin–phonon coupling from spin-projected unrestricted TDA

[`soc_phonon`](../electrolites/soc_phonon.py) differentiates the
zero-field Hamiltonian and all three Zeeman operators in a common
reference basis. It follows a whole group of states under nuclear
displacements. The result is a [`magrelax.SpinPhononModel`](M3_MAGRELAX.md)
with linear couplings for finite-field population and secular dynamics.

The most sensitive choices are the input root space, the retained magnetic
levels and the bath. On stationary CH₂, the smallest spin-free overlap
stays above 0.99968 in four calculations, yet the resulting one-phonon
rate varies by a factor of 1.69. Test convergence of the observable itself.

## Example

The following fixed geometry and small basis make it feasible to check
the overlap independently with every determinant. Use a stationary
geometry, converged Hessian and appropriate bath for a physical study.

```python
from pyscf import gto, scf
from electrolites import soc_phonon as sp

mol = gto.M(atom="C 0 0 0; H 0 .997 -.457; H 0 -1.06 -.437",
            spin=2, basis="sto-3g", verbose=0)

def solve(m):
    return scf.UHF(m).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)

def evaluate(m):
    mf = solve(m)  # use solve(m).to_gpu() for a CUDA electronic calculation
    return sp.frame(mf, states=[1, 2], lower=[2, 3], higher=1,
                    energy_model="projected_hf", spin_spin="full")

ref = evaluate(mol)
hessian = solve(mol).Hessian().kernel()
out = sp.derivatives(ref, hessian, evaluate, levels=3, step=.02, extrapolate=True)
print(out.root_overlaps.min(), out.overlaps.min())
print(out.model.frequency_cm, out.model.coupling_cm)
r = out.model.rates(20., field=[.123, .056, .31], fwhm=10.,
                    min_gap=.001, shape="damped")
print(r.gap_rate, r.magnetic_correlation().integral_time)
print(r.channels().fraction(minimum=10.))
```

The example gives approximately 5.52 s⁻¹ for the population gap and
0.181 s for the longitudinal magnetic correlation time on CPU. The last
line returns 1. All one-phonon events are at least ten half-widths away
from resonance. The numerical result depends strongly on the assumed
tail of the oscillator spectral density.

* `frame` takes the same roots and electronic options as
  [`soc_response.projected_multiplets`](M3_SOC_PROJECTION.md).
  Each input root is **one-based** in its TDA sector. The reference enters
  automatically. Each `Frame` retains a `result` with projected magnetic
  operators, the orbitals, and compact coefficients of the selected
  generators. `from_space(space, ...)` can reuse a solved
  `soc_response.multiplet_space` for several choices at one geometry.
* Choose consistent real canonical UHF or UKS references. The default
  `energy_model="tda"` assigns input TDA energies after symmetric
  orthogonalization. Conventional UHF also supports `"projected_hf"`
  with the physical Hamiltonian in the projected span. Check the Gram
  eigenvalues and any rank reduction at **every** geometry. The original
  input degeneracy tolerance is in hartree. The mixed-level grouping
  tolerance below is in cm⁻¹.
* Recompute the electronic states at each displaced geometry, keeping the
  atom order, orientation, orbital basis, SCF solution branch, grids,
  functional, SOC prescription and auxiliary bases consistent. The callback
  must return a `Frame` at the requested positions within $10^{-9}$ bohr.
  `align` checks the atom and basis data, reference family, interaction
  settings and orbital electron counts. `frame` also records the XC string.
  The precomputed space supplied to `from_space` does not store this string.
  The caller controls numerical grids and SCF settings.
* Use `spin_spin="full"` to include the
  [direct dipolar interaction](M3_SOC_PROJECTED_SSC.md) with the SOC.
  `spin_spin=None` selects SOC alone. For consistent on/off comparisons,
  apply `frame.with_interactions("soc")` or `"ssc"` at both the reference
  and **every** displaced geometry, then repeat `derivatives`. In the
  combined calculation each component includes changes in the common
  mixed subspace. Its derivative alone generally differs from a separate
  single-interaction calculation.

## Wavefunction overlap

`wavefunction_overlap(a, b)` returns the full complex matrix
$\langle a_i|b_j\rangle$ with reference states in rows. The two geometries
have independent real orbitals and a cross-AO metric $S_{ab}$. The
operator between them is spin scalar. For equal total spin $S$ and
magnetic quantum number $M$, its matrix element is independent of $M$.
For all other pairs it vanishes. This reduces the spin projection to
one integral in $u=\cos\beta$, with Gauss–Legendre weight
$(2S+1)w\cos^{2S}(\beta/2)/2$ for a pair of highest-weight generators.
We use the larger of the two frame quadrature orders. See
[Li and Chan, Eqs. 17–25](https://arxiv.org/pdf/1703.04789) and the
[projection conventions](M3_SOC_PROJECTION.md).

At each angle the spinor overlap is
$$
 F=C_a^\mathsf T
 \begin{pmatrix}
 c S_{ab}&-s S_{ab}\\ s S_{ab}&c S_{ab}
 \end{pmatrix}C_b,\qquad c=\cos(\beta/2),\quad s=\sin(\beta/2).
$$

The occupied block can be singular even for a regular many-electron
matrix element. Factor $F_{oo}=U\Sigma V^\mathsf T$. Write $x_0,y_0$ for
the reference coefficients of the two generators. Rotate their singles
to $X=U^\mathsf T X_0$, $Y=V^\mathsf T Y_0$, then form
$L=XF_{vo}V$ and $R=YF_{ov}^\mathsf T U$. Let $p$ be the product of
all singular values. $p_i$ omits index $i$ and $p_{ij}$ omits $i,j$.
The singles overlap divided by $\det(UV^\mathsf T)$ is

$$
\begin{aligned}
p x_0 y_0
&+\sum_i p_i \left(L_{ii} y_0+x_0 R_{ii}
+X_{i,:}F_{vv}Y_{i,:}^{\mathsf T}\right)\\
&+\sum_{i\ne j}p_{ij}
  \left(L_{ii}R_{jj}-L_{ij}R_{ij}\right).
\end{aligned}
$$

Prefix and suffix products evaluate these minors directly. One row and
one column replacement can repair up to two missing occupied directions.
See [Rodríguez-Laguna, Robledo and Dukelsky, Sec. III](https://doi.org/10.1103/PhysRevA.101.012105)
for singular determinant overlaps. The determinant sign matters when an
occupied orbital changes phase. The result uses the same orthogonalization
as the projected electronic calculation, expands all allowed $M$, then
applies the two complex mixing matrices on the left and right.

## State tracking and parallel transport

`align(a, b, levels=n, first=0)` selects a contiguous **zero-based** reference
window with at least two levels. The default spans the remaining levels.
The trial states may be reordered or lie in disjoint portions of the
trial spectrum. The two overlap checks serve different purposes.

1. The spin-free projected root spaces must have the same ranks in each
   spin and minimum principal cosine at least `minimum_root_overlap=.9`.
   A missing excited root can corrupt the SOC response while leaving a
   nearly unchanged ground doublet. `minimum_root_overlap=None` disables
   this check for explicit studies with different root pools. The mixed
   overlap check remains active.
2. Let $O$ contain the selected rows of the mixed-state overlap. Group
   adjacent displaced levels with gaps up to `degenerate_cm=1e-6`.
   Rank whole groups $G$ by $\sum_{ij,\ j\in G}|O_{ij}|^2/|G|$.
   This score is invariant under unitary rotations within a group.
   Reject a split reference or displaced group, a tied selection boundary
   or an incomplete Kramers pair. Require every singular value of the
   selected square block to reach `minimum_overlap=.9`.

For the selected block $O=X\Sigma Y^\dagger$, use the polar unitary
$W=XY^\dagger$. A displaced operator $A$ in its eigenstate basis becomes
$WAW^\dagger$ in the reference basis. This construction aligns each trial
directly to the center. It is invariant to arbitrary phases and rotations
of displaced degenerate eigenspaces and transforms covariantly under a
reference basis rotation. See [Kvaal, Eqs. 24–26](https://doi.org/10.1103/PhysRevC.78.044330)
and [Mariano, Mondal and Lunghi, Eqs. 15–20](https://doi.org/10.1021/acs.jctc.3c01130)
on the role of wavefunction overlaps and changes in the mixing coefficients.
`Alignment.indices` reports selected trial levels in energy order,
`rotation` gives $W$, and both sets of principal cosines are available.
If tracking fails, inspect the roots, include complete neighboring groups,
reduce the step and check the underlying orbitals.

## Derivatives and field conventions

`derivatives` uses [`magrelax.displacements`](M3_MAGRELAX.md) with a Cartesian
Hessian in hartree/bohr², optional atomic masses in amu and positive
internal frequencies after removing translations and rotations.
`modes` is an optional list of distinct zero-based indices in increasing
frequency order of the original mode list. The output follows the supplied
selection order. For normalized mass-weighted eigenvectors $u$, the
displacement in bohr is $z_{aI}=u_{aI}/\sqrt{2 M_I\omega_a}$ in atomic
units. The coordinate $t$ in $R(t)=R_0+t z_a$ is dimensionless.

* The central rule gives $D_h=[A(h)-A(-h)]/(2h)$, with `step=h`.
  `extrapolate=True` gives $D_h+(D_h-D_{2h})/3$ using trial displacements
  $+h,-h,+2h,-2h$. `correction_cm` and `moment_correction` report this
  change, which is a step diagnostic. Repeat with a second step and tight
  electronic tolerances. Check `overlaps`, `root_overlaps` and `indices`
  along the mode and sample axes.
* `model.coupling_cm` is the traceless Hamiltonian derivative in cm⁻¹
  including the zero-point amplitude. It equals
  `spin_free_cm + soc_cm + ssc_cm`. The common electronic energy shift
  drops out. The calculation checks the eigensystem and evaluates
  Rayleigh quotients to reduce noise in small splittings. Kramers
  splittings above $10^{-7}$ cm⁻¹ are rejected. In an isolated odd-electron
  pair each time-even term is scalar, so its centered derivative vanishes.
* `model.moment` stores the dimensionless operator $\mathbf A=\mathbf L+g_e
  \mathbf S$. The electronic moment is $-\mu_B\mathbf A$.
  `model.moment_derivative` has axes `(mode, xyz, level, level)`.
  `origin=None` follows the nuclear charge center. A supplied vector fixes
  the gauge origin in bohr. The [magnetic operator limits](M3_SOC_PROJECTED_MAGNETISM.md)
  apply, including finite-basis origin dependence.
* For a field in tesla, `model.rates` adds $+\mu_B\mathbf B\cdot\mathbf A$
  to the Hamiltonian and $+\mu_B\mathbf B\cdot\mathbf A'$ to the vertices
  in matching energy units. `gap_rate` is a population decay rate in s⁻¹.
  The integrated magnetic correlation time is a separate observable in
  seconds. Use `model.secular` to retain equal-frequency coherences at
  degeneracies. Save the field-independent model with `model.save_npz`.

* `quadratic=True` computes [second derivatives](M3_MAGRELAX_QUADRATIC.md)
  of both the spin Hamiltonian and the field operator. The three
  contributions `spin_free_curvature_cm`, `soc_curvature_cm` and
  `ssc_curvature_cm` sum to `model.quadratic_cm`. Inspect
  `pair_overlaps`, `pair_root_overlaps` and `pair_indices` for the
  corners involving distinct modes.

## Independent checks and reproduction

[Tests](../tests/test_soc_phonon.py) and
[benchmark](../benchmarks/soc_phonon.py) run from the repository root.

```bash
python -m pytest -q tests/test_soc_phonon.py
python -m benchmarks.soc_phonon
python -m benchmarks.soc_phonon --device gpu
python -m benchmarks.soc_phonon --basis def2-svp --cases CH2 --steps .02
python -m benchmarks.soc_phonon --basis def2-svp --cases CH2 --steps .02 --device gpu
python -m benchmarks.soc_phonon --equilibrium
python -m benchmarks.soc_phonon --equilibrium --device gpu
python -m benchmarks.soc_phonon --overlap
```

The fixed CH₂ geometry is the example above. The radical H₂O⁺ has
O at the origin and H at $(0,\pm0.759,0.586)$ Å, with `states=[1,2,5]`
and `higher=[1,2]`. Both use `projected_hf`, all-center SOMF, full SSC
and all three modes. The isolated ground triplet or doublet is retained
for the rate calculation. At each geometry the UHF orbitals are solved
anew. The following numbers use $h=0.02$, five points, 20 K,
$\mathbf B=(0.123,0.056,0.31)$ T, a width of 10 cm⁻¹ and `min_gap=.001`
cm⁻¹. The three gap columns are in s⁻¹. The last column gives the damped
longitudinal correlation time on CPU.

| System | Damped CPU | Damped A100 | Lorentzian CPU | Time (s) |
|---|---:|---:|---:|---:|
| CH₂/STO-3G | 5.51691630 | 5.51691523 | 2100.33736 | 0.181072 |
| H₂O⁺/STO-3G | 6.10410675e−5 | 6.10410675e−5 | 0.07141385 | 16382.41 |
| CH₂/def2-SVP | 2.26666699 | 2.26666710 | 1210.85803 | 0.414868 |

At $h=0.01$, the first two CPU damped gaps are 5.51691675 and
$6.10410677\times10^{-5}$ s⁻¹. For H₂O⁺ the field-free derivative of the
centered pair vanishes. The Frobenius norm of the Zeeman derivative is
0.00156038. Removing that derivative makes the two-level relaxation
vanish even in the applied field.

* An independent polynomial $S^2$ projector generates all magnetic
  components in 3,003 and 2,002 STO-3G determinants for CH₂ and H₂O⁺.
  Determinants of the cross-geometry alpha and beta minors give the full
  signed complex $16\times16$ overlap. The largest absolute difference
  for the first displacement across both steps and devices was
  $6.44\times10^{-15}$. Direct row and column replacements separately
  check zero through three missing occupied directions.
* The tests use a second Löwdin transport based on these determinant
  overlaps for a four-level CH₂ window and fixed gauge origin. They
  compare all three energy derivatives and the three Zeeman components.
  A stretched pair of normalized Gaussian orbitals gives a separate
  complex-step derivative of the analytic dipolar splitting. PBE0/UKS
  with the transverse kernel is checked on CPU for moving overlaps.
* Trial rephasing, rotations in a Kramers pair, occupied-orbital sign
  changes, a crossing from the bottom to the top of the spectrum,
  ambiguous groups and loss of an excited root are exercised explicitly.
  Direct finite differences of the unaligned field-dependent eigenvalues
  agree with the centered field slopes to $7.85\times10^{-9}$ cm⁻¹
  across the reported fixed geometries and steps.
* An independent one-phonon rate matrix uses the imaginary part of a
  retarded oscillator or a simple pole, forward and reverse thermal
  factors, and direct diagonalization. Its population gaps reproduce
  both bath choices in the table. Every one-phonon event in these
  examples is far off resonance.

### Stationary geometry and electronic truncation

`--equilibrium` solves for a stationary UHF/def2-SVP geometry of triplet
CH₂ with C at the origin and H at $(0,\pm1.86037029,-0.83943831)$ bohr.
The largest residual gradient was $2.91\times10^{-11}$ hartree/bohr.
The frequencies were 1199.324, 3287.904 and 3504.407 cm⁻¹. The calculation
caches the three solved TDA sectors at 13 geometries. At each point it
takes the first $(n_0,n_-,n_+)$ roots in the three sectors, includes the
reference and allows linear dependencies to be dropped by `projected_hf`.
All rates use the three lowest mixed states. The 20 K conditions are
unchanged. $D$ is the fitted axial parameter in cm⁻¹. The overlaps are
the smallest root and level cosines across all displacements.

| Roots | Mixed levels | $D$ | Root | Level | Damped gap CPU / A100 (s⁻¹) | Lorentzian CPU (s⁻¹) |
|---|---:|---:|---:|---:|---:|---:|
| 2, 3, 1 | 17 | 0.844760 | 0.999698 | 0.999983 | 1.955239 / 1.955239 | 882.122 |
| 8, 8, 4 | 55 | 0.864604 | 0.999911 | 0.999983 | 2.218173 / 2.218173 | 839.120 |
| 20, 20, 6 | 113 | 0.878734 | 0.999826 | 0.999983 | 3.190185 / 3.190184 | 1158.417 |
| 48, 48, 14 | 265 | 0.885264 | 0.999690 | 0.999983 | 3.302105 / 3.302107 | 1172.621 |

The root counts are input selections. Expanding the space changes the
projected states and the derivative. In the largest calculation the
Frobenius norms of the transported SOC, SSC and total derivatives are
0.001899, 0.037978 and 0.037568 cm⁻¹. These quantities can interfere.

### Two-phonon integration check

The benchmark uses the largest projected space above and retains three
electronic levels in both time orderings. The symmetric quadrature includes
signed frequencies with both phonon magnitudes between 0 and 4800 cm⁻¹.
It uses the damped response at 300 K and a 1 cm⁻¹ principal-value
regulator. An independent adaptive quadrature evaluates the full signed
domain with an explicit sum over intermediate states, a complex retarded
response for the damped bath and the real part of a complex resolvent for
the propagator. The two-linear-vertex approximation omits explicit
quadratic vertices and retains regularized sequential resonances.
See the [bath equations](M3_MAGRELAX.md#bath-and-rate-equations) and
[Kragskow et al., Eqs. 40–49](https://doi.org/10.1039/D2CS00705C).

Each direction of each electronic transition is integrated separately
in the independent calculation, using the intersection of
$[-u,u]$ and $[d-u,d+u]$ with $d=E_i-E_f$ and $u=4800$ cm⁻¹.
It constructs both uphill and downhill rates without imposing detailed
balance. The CH₂/STO-3G regression checks the resulting equilibrium flux
symmetry, every entry of the two-phonon generator and its spectral gap.

The following stationary CH₂/def2-SVP repeat uses a fresh electronic solve
on each device. The gap and single transition in the table are from the
**two-phonon channel alone**, in s⁻¹. The grid parameter gives the number
of panels over the nominal positive frequency interval. Subintervals
are rounded up separately.

| Panels | CPU gap | A100 gap | CPU rate, 0 ← 1 | A100 rate, 0 ← 1 |
|---:|---:|---:|---:|---:|
| 800 | 5.256035e−9 | 5.256038e−9 | 1.48277326e−8 | 1.48277348e−8 |
| 9600 | 5.499081e−9 | 5.499084e−9 | 1.61783594e−8 | 1.61783618e−8 |
| 19200 | 5.499075e−9 | 5.499078e−9 | 1.61783622e−8 | 1.61783646e−8 |
| 38400 | 5.499075e−9 | 5.499078e−9 | 1.61783622e−8 | 1.61783646e−8 |

Adaptive integration gives $1.617836216883639\times10^{-8}$ and
$1.617836459480007\times10^{-8}$ s⁻¹ for 0 ← 1 on the CPU and A100
electronic inputs, respectively. Both 38400-panel rates differ from
the corresponding adaptive value by less than $6\times10^{-21}$ s⁻¹.
Using 800 panels underestimates this rate by 8.35%. The combined CPU
gap is 49.9941438193 s⁻¹, compared to 49.9941437971 s⁻¹ from one phonon.
The generators add before diagonalization. The isolated channel gaps
do not add to the combined gap.

A separate repeat solved the electronic problem again and checked all
six ordered transitions of the retained three-level manifold. The table
uses the same 38400-panel grid, in s⁻¹. The adaptive comparison includes
the independently integrated uphill rates and the diagonal entries
needed to conserve probability.

| Electronic solve | Grid gap | Adaptive gap | Max absolute generator difference | Max adaptive equilibrium flux imbalance |
| --- | ---: | ---: | ---: | ---: |
| CPU | 5.499075116138e−9 | 5.499075116123e−9 | 1.67e−20 | 1.66e−24 |
| A100 | 5.499076807927e−9 | 5.499076807912e−9 | 1.67e−20 | 6.62e−24 |

The largest adaptive quadrature error estimate was 1.94e−18 s⁻¹.
The smaller observed differences measure agreement between two integration
methods on the same input. Changes from repeating the electronic solve
are larger. For example, the two A100 grid gaps differ by about 2.4e−7
relative.

### Device and timing

`device="auto"` follows the reference electronic backend for the overlap.
Set `device="gpu"` or `"cpu"` in `wavefunction_overlap`, `align` or
`derivatives` to override it. The choice is independent of the electronic
solver in the callback. The cross-AO metric comes from PySCF on CPU.
The spinor transformations, SVD of occupied blocks, minors, singles
contractions and final complex mixing run on the selected device. The
overlap returns to host memory. Group selection, polar alignment, operator
transport, differentiation and the population solve use the CPU.
`RamanGrid.backend` separately controls two-phonon contractions.

On one shared Perlmutter A100 and one host BLAS thread, the reported
times in seconds include device synchronization. `--overlap` takes two
identical input snapshots for the two devices, with 866 levels per
geometry for CH₂/def2-SVP using one-electron SOC. The timing includes
transfers and excludes the electronic solve. The maximum signed complex
difference was $3.67\times10^{-15}$.

| Timed work | CPU | A100 |
|---|---:|---:|
| Full overlap, first call | 0.23047 | 0.37183 |
| Full overlap, median of next three | 0.22322 | 0.02142 |
| 12 CH₂/STO-3G displaced calculations | 1.79 | 24.01 |
| 12 H₂O⁺/STO-3G displaced calculations | 1.32 | 11.80 |
| 12 CH₂/def2-SVP displaced calculations | 6.10 | 75.79 |

The last three rows are the fixed-geometry five-point runs at $h=0.02$.
They exclude the reference and Hessian setup and include the displaced
SCF and TDA calculations. These small systems favor CPU throughout.
The benchmarks solve UHF and the Hessian on CPU and use the selected
device for TDA and projection. The fixed-geometry runs also request SOMF
on that device. The stationary series holds SOMF on CPU for both backends.

## Scope and comparisons

[ORCA 7 MAGRELAX, section 5.31](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html)
describes QDPT input and a CASSCF example with `projectHSOC`,
`projectedstates`, `domagrelax` and numerical `DERHSOC`. The
[existing ORCA controls](M3_MAGRELAX.md) exercise the CAS and bath paths.
We found no documented matching ORCA calculation with these projected
unrestricted TDA generators. The comparisons above test the Electrolites
model independently.

All vertices describe isolated molecular vibrations and the selected
electronic space. The model neglects phonon dispersion, acoustic modes,
field redistribution outside the retained manifold, and higher-order
relativistic magnetic operators. Test the bath, intermediate states,
vibrational treatment and electronic truncation before quantitative use.
The rates here serve as numerical controls.

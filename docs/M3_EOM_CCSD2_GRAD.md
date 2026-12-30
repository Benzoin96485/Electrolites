# Analytic RHF EOM-CCSD(2) derivatives (G09/G10)

The `eom_ccsd2_grad` module differentiates the
[full RHF EOM-CCSD(2) Jacobian](M3_EOM_CCSD2_LEFT.md) in its singlet
EE, IP and EA sectors. One call returns a total nuclear gradient,
relaxed spin-summed AO density and permanent dipole for the state and
the MP2 reference. Their differences are derivatives or properties of
the signed energy difference $\omega$. Energies are in Eh, distances in
bohr, gradients in Eh/bohr and dipoles in $e\,a_0$.

```python
from pyscf import gto, scf
from electrolites import eom_ccsd2_grad

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H .015 -.757 .587",
            basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
r = eom_ccsd2_grad.kernel(mf, "IP", index=0)
print(r.energy, r.reference_energy, r.omega)
print(r.gradient, r.relative_gradient)
print(r.dm1, r.difference_dm1)
print(r.dipole, r.reference_dipole, r.relative_dipole)
print(r.root_residual, r.z_residual, r.orbital_residual, r.density_error)

# A separate correlation fit, frozen O 1s and no coordinate derivatives
a = eom_ccsd2_grad.kernel(mf, "EA", density_fit=True, auxbasis="cc-pvdz-ri",
                          frozen=1, gradient=False, origin="charge")
print(a.field_derivative, a.ndo().occupations)
print(a.analyze()["mulliken"]["charges"])
```

The energy is $E_\mathrm{RHF}+E_\mathrm{corr}^\mathrm{MP2}+\omega$.
For EA, $\omega=E_{N+1}-E_N$ is **minus** the affinity. With
$h(\mathcal E)=h+\mathcal E\cdot(r-O)$ and the corresponding
nuclear potential, the total energy derivative is `field_derivative`
or $-\boldsymbol\mu$. The default origin $O$ is zero. Supply a point
in bohr, `'charge'` or `'mass'`. Shifting it by $a$ changes a dipole
by $-Q a$ for total charge $Q$. A real symmetric AO perturbation $V$
enters as $\mathrm{Tr}(D V)$. Use `dm1` for a total energy and
`difference_dm1` for $\omega$. These relaxed energy derivatives do
not represent transition moments. `gradient=False` omits the nuclear
derivatives while retaining relaxation of both densities.

## Domain and controls

* Use a converged, real, closed-shell molecular RHF reference in vacuum
  with all electrons, no ghosts, integer occupations, a full orthonormal
  MO basis and a positive occupied–virtual gap. Nuclear gradients require
  the standard one-body Hamiltonian. SCF fits must include both J and K.
  Correlation fitting uses `density_fit=True` and an independent auxiliary
  basis, defaulting to PySCF's MP2 fit. Fits require spherical AOs and
  the full correlation fit rank. Conventional integrals permit Cartesian AOs.
* `frozen` accepts a core count or distinct zero-based MO indices,
  including nonconsecutive occupied and virtual orbitals. A selection
  splitting a degenerate occupied or virtual block within $10^{-7}$ Eh
  raises. The orbital subspaces and auxiliary rank must vary smoothly.
* The default `backend="gpu"` uses the [paired Davidson solver](M3_EOM_CCSD2_LEFT.md),
  the CuPy tensor adjoint and RHF response, and GPU correlation fit
  contractions when fitted. Exact correlation uses the packed host AO
  two-body derivative contractor. One-body dipole integrals and result
  arrays are on the host. `backend="cpu"` uses a dense PySCF right
  Jacobian and a two-sided eigensolve up to 1200 configurations. It
  needs neither CuPy nor GPU4PySCF. No iterative CCSD amplitude or Lambda
  solve enters either route. Both paths keep the three-virtual blocks
  in memory. The exact AO derivative uses a packed AO pair matrix.
* `index` is zero-based within the selected sector and includes
  satellite roots. The solver requests at least one further root if
  available and checks the immediately surrounding gaps. The iterative
  search inherits the [root-ordering limitations](M3_EOM_CCSD2_LEFT.md)
  of the paired solver. A small residual does not certify spectral
  completeness. Inspect character before following a root under a
  large displacement.
* An isolated real root is required by default. `group_degenerate=True`
  differentiates the centroid of the whole group selected by `index`
  and `degeneracy_tol` (default $10^{-7}$ Eh). A group is bounded by
  its total width and must also be separated on either side by more
  than this tolerance. `indices` and `gap` report the group and nearest
  computed external gap. Bad overlaps, nonconvergence, large root
  residuals, failed density reconstruction and orbital stationarity
  failures all raise. This path covers the unpartitioned valence model
  without CVS or open-shell extensions. For splitting slopes, limiting
  branches and full derivative matrices of a genuinely degenerate group,
  see [EOM-CCSD(2) degeneracies](M3_EOM_CCSD2_DEGENERATE.md).

## Response equations

[Goings, Eqs. (7.11)–(7.12) and Appendix D](https://digital.lib.washington.edu/researchworks/bitstream/handle/1773/39985/Goings_washington_0250E_17166.pdf?isAllowed=y&sequence=1#page=100)
gives the neutral blocks.
[Lange and Berkelbach, Eq. (37)](https://arxiv.org/pdf/1805.00043#page=8)
describe the charged-state approximation.
[ORCA 7 section 5.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
specifies the RHF `CCSD2` option. The derivative below follows by
differentiating the actual Electrolites excitation operator. The ORCA
comparison uses displaced right-root energies only.

For $g_{ijab}=(ia|jb)$, $S=2-P_{ab}$ and
$\Delta_{ijab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b$, the
reference has $t_1=0$, $t=t_2=g/\Delta$. Write $\bar H=e^{-T_2}He^{T_2}$,
$B_\nu=R_\nu|\Phi\rangle$ and $G=B^TB$. The packed columns are

$$
 J_{:\nu}=G^{-1}B^T[\bar H,R_\nu]|\Phi\rangle .
$$

For neutral states see the residual Jacobian in
[Kjønstad, Folkestad and Koch, Eqs. (5)–(7)](https://arxiv.org/pdf/2004.07773#page=5).
At first-order doubles the CCSD singles residual $Z_1$ generally
survives. Simply projecting $(\bar H-E)R_\nu|\Phi\rangle$ would lose
the subtraction involving $R_1 Z_1$. Direct differentiation of the
commutator keeps that subtraction and its response. The singles
amplitude and $F_{ov}$ vanish identically along the canonical RHF
path. $F_{oo}$ and $F_{vv}$ remain full matrices in the derivative.

In Euclidean packed coordinates normalize $L_i^T R_j=\delta_{ij}$.
An isolated eigenvalue has $d\omega=L^T(dJ)R$. For an isolated
group use the trace over these contractions divided by the number
of roots. Packed singlet doubles have one entry for an unordered
pair of excitation labels. On expansion, each off-diagonal entry of
the covector carries weight $1/2$ and the diagonal entry carries
weight one. The metric is already accounted for by the left solve.

With fixed left and right vectors define
$P=(Sg):t+L^T J(t,F,V) R$. The [tensor adjoint](../electrolites/_eom_ccsd2_response.py)
forms its partial derivatives with respect to $t$, two Fock blocks
and chemists' ERIs. The bare four-virtual ladder is independent of
$t$. Its partial derivative with respect to $(ae|bf)$ is
$\sum_K L_{Kab} R_{Kef}$ for a hole label or hole pair $K$.
Streaming slabs in $a$ bounds that working array.

Let $\Pi x_{ijab}=(x_{ijab}+x_{jiba})/2$. Write the first-order
constraint in a moving MO basis as $g-\mathcal D(F)t=0$, where
$\mathcal D$ acts with $+F_{oo}$ on both occupied indices and
$-F_{vv}$ on both virtual indices. The transpose equation for the
amplitude multiplier at the canonical point is

$$
 \lambda=\frac{\Pi(\partial P/\partial t)}{\Delta}.
$$

Add $\lambda$ to the $g$ derivative, and add the following corrections
to the direct Fock derivatives before symmetrizing them,

$$
 \delta D_{ik}=-2\sum_{jab}\lambda_{ijab}t_{kjab},
 \qquad
 \delta D_{ac}= 2\sum_{ijb}\lambda_{ijab}t_{ijcb}.
$$

The off-diagonal terms make this form regular inside an intact
degenerate occupied or virtual block. For rotations between active and
frozen orbitals impose stationarity of the selected spectral projector.
The [RHF response code](../electrolites/_radc_relax.py) solves the
occupied–virtual Z equation and contracts the relaxed density,
energy-weighted density and two-electron adjoint with the nuclear
derivatives. RI includes both three-center and Coulomb metric terms.
Only orbital response and AO integral machinery are shared with ADC.
At fixed $t$ the integrand is homogeneous of degree one in $F,V$.
Its contraction with the relaxed Fock-block and ERI partial derivatives
must reproduce $E_\mathrm{corr}^\mathrm{MP2}+\omega$. The code checks
this identity and $\mathrm{Tr}(D S_\mathrm{AO})=N,N-1,N+1$ for
EE, IP and EA respectively.

## Independent controls

```sh
python -m pytest -q tests/test_eom_ccsd2_grad.py
python -m pytest -q tests/test_eom_ccsd2_grad_gpu.py
python -m benchmarks.eom_ccsd2_grad
python -m benchmarks.eom_ccsd2_grad --gpu
```

The [benchmark](../benchmarks/eom_ccsd2_grad.py) rebuilds RHF at each
displacement. It uses two central differences and
$[4d(h/2)-d(h)]/3$ with $h=10^{-3}$ bohr for coordinates and
$10^{-4}$ in atomic units for electric fields or a general real
symmetric AO perturbation. Each geometry has three sectors plus the
MP2 reference. The checks include translations and the sign and origin
dependence of charged-state dipoles.

For asymmetric H₄/STO-3G the [independent fermion calculation](../benchmarks/eom_ccsd2_h4.py)
builds the similarity transform and every projected commutator column
in a 256-dimensional Fock space. Both conventional correlation and
cc-pVDZ-RI correlation use exact RHF orbitals. The CPU column checks
compare all three reduced actions with this construction within
$10^{-9}$ Eh. A second projection deliberately replaces the commutator
by the shifted product. With conventional integrals, the errors in
directional nuclear derivatives from that replacement were
$+9.59\times10^{-4}$ (IP), $-5.53\times10^{-4}$ (EA) and
$+1.24\times10^{-3}$ (EE) Eh/bohr. The resulting absolute field
derivative errors were 0.00307, 0.00366 and 0.00483 a.u. respectively.

For water/STO-3G the independent control diagonalizes PySCF right
actions at each displacement. The frozen and fit choices were

| SCF | Correlation | Frozen MOs |
| --- | --- | --- |
| Exact | Exact | 1 and 6 |
| Exact | cc-pVDZ-RI | 0 |
| def2-universal-jkfit | Exact | 0 |
| def2-universal-jkfit | cc-pVDZ-RI | 0 and 5 |

Maximum absolute errors across these six H₄/water controls and the
four energies in each, after extrapolation, were

| Derivative | CPU without CuPy | A100 |
| --- | ---: | ---: |
| Geometry (Eh/bohr) | 2.87e-10 | 3.05e-10 |
| Uniform field (a.u.) | 3.06e-9 | 2.20e-9 |
| General AO operator (a.u.) | 1.16e-9 | 1.47e-9 |

The A100 benchmark starts with PySCF RHF. The separate GPU regression
also converges RHF on the device, checks all four water settings,
and blocks the CPU eigensolver and iterative CCSD Lambda calls.
Pyramidal NH₃/STO-3G with the N core frozen gives a twofold group at
indices 1–2 in each sector. The centroid is independent of which
index selects it. Its in-plane dipole vanishes by symmetry.

## ORCA 7.0.0 convergence controls

The water example above uses exact correlation and no frozen core.
Only the first hydrogen moves, in $z$ by $\pm0.02,\pm0.01,\pm0.005$
bohr. The [generator and parser](../benchmarks/eom_ccsd2_grad_orca.py)
check the echoed input, the SCF and EOM convergence modes, the CCSD(2)
banner, converged EOM iterations and normal termination. For every file
the final single-point energy agreed with the printed MP2 total plus
the first RHS root to within the rounding of the six-decimal `IROOT`
and nine-decimal reference. The comparison uses the 12-decimal final
energy, avoiding a $10^{-4}$ Eh/bohr rounding uncertainty at the
smallest step. All printed first-to-second root gaps exceeded 0.073 Eh.
The [archive](../benchmarks/data/eom_ccsd2_grad_orca7.json) contains
150 single points, including the three center-only negative controls.
Generating the inputs and parsing the outputs run on the host. Replaying
all sectors in the last command requires a GPU because the cc-pVDZ EE
space exceeds the dense CPU solver limit.

```sh
folder="$SCRATCH/eom2-water-grad"
python -m benchmarks.eom_ccsd2_grad_orca --inputs "$folder"
for run in "$folder"/*/*; do
    (cd "$run" && "$ORCA" calc.inp > control.out 2>&1)
done
python -m benchmarks.eom_ccsd2_grad_orca --extract "$folder" > "$folder/results.json"
python -m benchmarks.eom_ccsd2_grad_orca
```

Set `ORCA` to the absolute executable path and choose a fresh folder.
The final command compares the distributed archive with an A100 run.
The following errors are ORCA minus Electrolites in $10^{-9}$ Eh/bohr,
using the two smallest steps for the extrapolated total derivative.

| Profile | Single-point settings | EE | IP | EA |
| --- | --- | ---: | ---: | ---: |
| `orca` | VeryTightSCF, `NRoots 3`, `DTol 1e-8` | −12.3 | −1133 | −462 |
| `tol` | `orca` plus `TolE 1e-13` | +84.6 | −965 | −540 |
| `tight` | Explicit all-criteria SCF below | +82.5 | −966 | −542 |
| `dtol` | `tight` with `DTol 1e-14` requested | +82.5 | −966 | −542 |
| `n6` | `tight` with `NRoots 6` | +82.5 | −106 | −12.7 |
| `collective` | `tight` with `CheckEachRoot false` | +2.14 | −65.9 | +2.36 |
| `both` | `tight` with both of the previous changes | +2.34 | +2.81 | +2.36 |

`VeryTightSCF` printed the `Total+1el-Energy` criterion with a final
maximum density change of $4.12\times10^{-6}$ at the center, above the
listed $10^{-8}$ density threshold. Tightening only `TolE` reduced that
change to $2.45\times10^{-7}$. The `tight` profile used `NoSOSCF NoTRAH`
and `ConvCheckMode 0` with `TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
TolErr 1e-10 TolG 1e-10 TolX 1e-10 MaxIter 250`. This brought the
density change to $3.28\times10^{-11}$, leaving a substantial IP
difference. In all 21 `dtol` runs ORCA warned that it set `RTol=1e-8`,
reported the $10^{-8}$ EOM threshold and reproduced the `tight`
results. Turning off `UseEOMOptD` alone (`opt`) also left all three
`tight` center energies unchanged to the printed precision.

With the same strict SCF reference, changing only `CheckEachRoot`
from its default to false changed the reported convergence check
from separate tests to the maximum residual. The IP center energy
difference fell from $-6.76\times10^{-7}$ to $-2.27\times10^{-8}$
Eh. Requesting six roots at the latter setting left a difference of
$-7.32\times10^{-10}$ Eh. In both six-root profiles ORCA optimized
**five** IP roots at each point, equal to the number of occupied
orbitals. EE and EA returned six each. The archive preserves the
actual counts and all printed right energies. Across all three sectors
the `both` center energy errors were below $1.6\times10^{-9}$ Eh.
These controls isolate sensitivity to the ORCA EOM stopping and
subspace settings for this molecule. They cannot identify an internal
residual definition or establish a general accuracy guarantee.
The [source manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eom.html)
lists `DTol` and `CheckEachRoot`. The observed floor refers to the
tested executable and inputs.

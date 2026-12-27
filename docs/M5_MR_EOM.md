# H09 · Multireference EOM-CC and EOM-CCPT

**Partial coverage.** The CPU solver computes all three transformation
sequences on a solved real, restricted molecular CASCI or CASSCF reference.
The [spatial expansion](M5_MR_EOM_SPATIAL.md) extends the tests to
72 correlated MOs, including the formaldehyde example from §3.23.1 of
the ORCA 7 manual without virtual orbital truncation. The method still
has substantial memory and CPU costs. The [optional SXD and U
conventions](M5_MR_EOM_WICK.md) reduce the 515.31 μEh difference
against ORCA 7.0.0 on state-averaged H6/6-31G to 1.19 nEh for
iterative SXD. The [CAS(1,1) reduction](M5_MR_EOM_SXD.md) reproduces
60 additional CC and CCPT roots within 1.98e−10 Eh. Results on this
page use the default KM equations unless explicitly indicated.

## Usage

```python
from pyscf import gto, mcscf, scf
from electrolites import mr_eom

mol = gto.M(atom="H 0 0 0; H .1 0 1.5; H .2 .1 4.2; H 0 .4 6.5",
            basis="sto-3g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 2, 2).run()
spectrum = mr_eom.kernel(mc, {0: 3, 1: 1}, level="U", ccpt=True)
print(spectrum.e_tot, spectrum.excitation_ev)
for state in spectrum.states:
    print(state.spin, state.root, state.ref_weight)
print([(s.name, s.iterations, s.residual) for s in spectrum.steps])
```

This example gave −2.16486768 Eh for the first singlet and −1.95400256 Eh
for the first triplet. The keys of `roots` are spin **S**, so the request
above asks for three singlets and one triplet. Roots follow request order
and increasing energy within each spin. `excitation_ev` uses the lowest
returned energy as its origin. `states` holds normalized eigenvectors and
weights by (inactive holes, virtual particles). `codes` packs the alpha
occupations into the low bits, followed by beta occupations.
`constant`, `h1` and `eri` give the final vacuum-normal effective Hamiltonian,
with `eri` in chemists' order.

The levels follow [ORCA 7, section 3.23, Tables 3.70 and 3.71](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mreom.html).
The default spaces include the CAS, 1h and 1p classes.

| `level` | Transformations | Other classes |
| --- | --- | --- |
| `"T"` | T, T† | 2h, 1h1p, 2h1p |
| `"SXD"` | T, T†, S+X+D | 2h |
| `"U"` (default) | T, T†, S+X+D, U | None |

For T and SXD the `excitations` option replaces these classes except
for the CAS and can vary by spin. Use `result.diagonalize(roots, excitations=...)`
to reuse a stored Hamiltonian. See [class choices and the CAS-only
indexing control](M5_MR_EOM_CLASSES.md), including ORCA 7.0.0 examples
in which a change in another spin block affects the reported CAS spectrum.

`ccpt=False` iterates T, SXD and U as applicable. `ccpt=True` estimates T
and SXD perturbatively and still iterates U. A perturbative step reports
the residual of its estimate, which can be appreciable. An iterative step
must satisfy `tol` (default $10^{-8}$ Eh) within `max_cycle` (100) or the
calculation raises. A state average uses `mc.weights` and the full determinant
arrays in `mc.ci`. All requested EOM spins share the same amplitudes.
`frozen` counts leading doubly occupied MOs. Their Coulomb and exchange
potential and energy are included exactly. The code checks orthogonality,
normalization, the active CI eigenvectors and the CAS energy against the
conventional-integral Hamiltonian.

`algebra="auto"` uses explicit particle sectors for 2–6 correlated MOs,
direct four-body traces for 7–16, and spin-free spatial contractions
above 16. `spectrum.algebra` reports the choice. Set `algebra="explicit"`
(up to seven MOs), `"traced"` (up to 31) or `"spatial"` for a specific
implementation of the same retained terms. `Step.initial_residual`
and `Step.residual` report maximum absolute coefficients before and after
iteration. `Step.initial_doubles_norm2` gives the starting spin-adapted
doubles norm $\frac12\sum_{pqij}(2Y_{pqij}-Y_{pqji})Y_{pqij}$.

Set `sxd_equations="orca7"` to test an empirical quadratic subtraction
for one or more active orbitals. The SXD step also reports the
unmodified `km_residual`. At U, this option selects the midpoint of
the incoming and outgoing exchange block. Override that choice with
`u_vertex="outgoing"` or `"midpoint"`. The default `sxd_equations="km"`
uses the outgoing block. `diis_space` sets the mixing history (14).
Use `Step.unprojected_residual` to inspect the effect of pair selection.

The [dense Newton option](M5_MR_EOM_NEWTON.md) computes an analytic
Jacobian for any iterative stage, including the alternate SXD equations.
Use e.g. `solver={"T": "newton-line", "SXD": "newton"}` to search the
T step length, take full SXD steps and keep DIIS for U. The water
example reaches different solutions of the same projected T equation.
Compare unprojected residuals and state character before interpreting
a converged spectrum.

For large T or SXD spaces, the [Newton–Krylov solver](M5_MR_EOM_KRYLOV.md)
contracts the Jacobian with trial vectors on the CPU or on one CUDA
device. The H₂CO example solves 161,595 T equations without a dense
Jacobian and compares the reference weights of all twelve final roots.

### Choosing an active space

Use [CIS natural orbitals and per-state projections](M5_MR_EOM_CIS.md)
to inspect a proposed active space before starting a new CASCI. Supply
RHF or a solved restricted CAS orbital frame. The optional construction
leaves the original object untouched. It does not discard any orbital.

### Core and virtual orbital selection

The optional selection follows [ORCA 7, section 3.23.5](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mreom.html)
Eqs. (3.182)–(3.187). This example runs from a source checkout using an
archived ORCA CASSCF orbital basis. It deliberately uses large percentages
to exercise the code on the eight-orbital H8 chain.

```python
import json
from benchmarks.mr_eom_selection import DATA, reference
from electrolites import mr_eom

mc = reference("H8", json.loads(DATA.read_text()))
window = mr_eom.select_orbitals(mc, core_threshold=20, virtual_threshold=20)
print(window.ncorrelated, window.frozen)
print(window.core.discarded_percent, window.virtual.discarded_percent)
r = mr_eom.kernel(mc, {0: 3, 1: 1}, level="T", ccpt=True,
                  orbital_selection=(20, 20))
print(r.e_tot)
```

`kernel` leaves the orbital space unchanged by default. The separate
`select_orbitals` diagnostic defaults to (0, 1) percent and returns the
same `Selection` structure as `r.selection` in a selected calculation.
It forms the active block of the Hamiltonian and the three integral blocks
needed for first-order doubles. EKT ionization and attachment modes enter
the denominators before either cutoff is applied. No full four-index
tensor over the original MO space is required.

For each space, the T contribution and the S or S+U contribution to the
selection density are rescaled to equal trace. If only one contribution
exists, that one determines the spectrum. A zero trace in both leaves the
space intact. `core` and `virtual` each report the ascending eigenvalues,
cumulative percentages, number discarded and retained size. The algorithm
discards the largest prefix whose cumulative weight lies strictly below
the requested percentage in $[0,100)$. Within roundoff it treats equality
as retained. A tie at the boundary, within $10^{-9}$ times the spectral
radius, retains the full degenerate group.

The original frozen prefix and active columns stay unchanged. Newly
discarded occupied modes follow the original frozen prefix in `mo_coeff`.
They are doubly occupied in the reference and frozen in the correlated
calculation. The discarded virtuals are removed. The code verifies the
active eigenstates and reference energy before and after selection. It
never alters the supplied CAS object. The selected Hamiltonian acts on
`window.mo_coeff[:, window.frozen:]`. A change in `frozen` in the initial
reference changes which orbitals enter the selection densities.

`mc.max_memory` in MB bounds separate array estimates for selection,
the transformations and the final CI. Selection counts AO matrices and
the three active-containing doubles blocks. The transform budget includes
the history vectors and either spatial tensors or spin-conserving
coefficients with spectator maps. The CI budget counts permitted
determinants before construction. The dense default counts common
two-electron removal links through 31 MOs and budgets batches of those
links for wider strings. The [direct CI option](M5_MR_EOM_DIRECT.md),
`ci_solver="direct"`, applies the Hamiltonian through a signed removal
map and small pair matrices. It budgets their working arrays, the CAS
principal block and the block Davidson space. With
`ci_solver="direct-cuda"` CuPy evaluates the pair products and Davidson
vectors on one device. Both modes check final residuals on CPU. Use `ci_tol`,
`ci_max_cycle` and the returned `ci_info` for the final eigensolve.
The estimates exclude process overhead and some third-party
workspace. Exceeding a budget raises `MemoryError`. The spatial backend
supports arbitrary-width determinants. Memory and time limit the accessible
space. The solver never tightens an orbital
cutoff to fit a budget.

### State densities, absorption, circular dichroism and spin–orbit coupling

Use the spin-free result from the first example.

```python
dm = mr_eom.density(spectrum, 0, ao=True)
tdm = mr_eom.density(spectrum, 0, 1)
prop = mr_eom.properties(spectrum, origin="mass")
print(prop.state_dipoles, prop.final, prop.oscillator_strength)
print(prop.rotatory_strength_cgs)
mixed = mr_eom.state_interaction(spectrum)
print(mixed.levels_cm, mixed.dipole().shape)
```

These properties use the **bare final CI vectors**. As discussed in the
[ORCA 7 manual, section 3.23.1](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mreom.html),
the property operators omit all similarity transformations. The moments
are unrelaxed and should be used for qualitative interpretation. They do
not include wavefunction response or a transformation of the dipole
operator by the coupled-cluster amplitudes.

* `density(result, bra, ket)` returns the spin sum of
  $\langle\mathrm{bra}|a^\dagger_p a_q|\mathrm{ket}\rangle$. The first
  axis is the creation index. The default basis is the correlated MOs.
  Omit `ket` to get the state density. `ao=True` includes both the
  original and newly frozen core in diagonal densities. State indices
  are zero-based positions in `result.states`.
* `properties` defaults to the lowest-energy initial state. `final` lists
  all higher states in request order. Spin-forbidden intensities are zero.
  The length-form oscillator strength is $2\Delta E|\mathbf d|^2/3$,
  with $\Delta E$ in Eh. `electric` gives the transition electric dipole
  and `magnetic_imag` gives the imaginary part of the orbital magnetic
  dipole, both in atomic units with the initial state on the left. The
  rotatory strength is $-\mathbf d\cdot\mathrm{Im}\,\mathbf m$.
  `rotatory_strength_cgs` converts to $10^{-40}$ esu² cm². The origin
  defaults to the center of mass. `"charge"` and points in bohr are also
  accepted. The length-gauge rotatory strengths can depend on this choice.
* `state_interaction` uses [the existing QDPT solver](M2_CAS_QDPT.md)
  for first-order spin–orbit mean-field (SOMF) coupling of all returned
  multiplets. It uses the spin-free MR-EOM energies on the diagonal and
  the density of the lowest returned state in the SOMF operator. Pass
  `density_ao` to choose a different mean field. The default `method="exact"`
  uses four-center Coulomb and exchange integrals. `mixed.soc` is in Eh.
  `mixed.dipole()` gives the complex electric dipole matrix in the mixed
  basis. `mixed.levels_cm` reports energies relative to the lowest mixed
  level in cm⁻¹.

For these observables the code matches common $(N-1)$-electron strings
of the selected determinants. It uses the PySCF per-spin string phase for
spin flips. The full CI tensor is only built on an explicit request for
`mixed.states[i].highest`, `ci` or `components`. A separate memory estimate
guards that conversion, which can be much larger than the EOM space.
Dense PySCF spin components require fewer than 64 MOs. The selected
transition densities and `spin_blocks` work for wider strings.

## Operator and metric conventions

The implementation follows [Huntington's thesis, chapter 3](https://uwspace.uwaterloo.ca/items/8e294187-eb41-43f8-8468-a1e8781952fd)
and the [MR-EOM study of the transformation sequences](https://doi.org/10.1021/acs.jctc.5b00799).
Lowercase $i,j$ range over inactive and active orbitals together, $c,d$
over inactive orbitals, $w,x$ over active orbitals and $a,b$ over virtual
orbitals. Each generator uses spin-free amplitudes, stored in creation then
annihilation order. $W_{pqrs}$ stands for $(pr|qs)$.

* In `_mr_eom_algebra.py` ordered spin-orbital subsets encode antisymmetry.
  Spectator addition lifts vacuum coefficients to particle sectors 0–4
  for the explicit solver and 0–3 for direct traces.
  A triangular subtraction recovers vacuum coefficients from those matrices.
  Kutzelnigg–Mukherjee (KM) normal ordering contracts spectators with the
  spin-averaged ensemble RDMs. The one-spin density is $d=\gamma/2$ and the
  opposite-spin pair density is $A_{pqrs}=(2\Gamma_{pqrs}+\Gamma_{pqsr})/6$.
  Cumulants above order two are discarded.
* For ordinary exponentials the solver retains
  $K=H+[H,Y]+\frac12[[H,Y],Y]$. Each input has at most two-body rank.
  Consequently the nested commutator has rank at most four. The output is
  converted to KM order **before** retaining ranks zero through two.
  T contains $i\to a$ and $ij\to ab$ excitations. The singles residual is
  the projected per-spin expectation with the one-body density and two-body
  cumulant. Doubles use $K^{ab}_{ij}$ directly. The next generator is $-T^\dagger$.
* SXD covers $cd\to aw$, $cx\to aw$ and $xc\to aw$. Its KM-ordered
  exponential is $W=1+Y+\{Y^2\}/2+\dots$. Expanding $W^{-1}HW$ adds
  $[H,\{Y^2\}-Y^2]/2$ to the ordinary expression. Since $Y$ is pure KM
  rank two, the quantity in the inner difference is minus the KM terms
  through rank three of $Y^2$. U covers $cd\to wx$ and uses an ordinary
  exponential. Both steps use the corresponding KM two-body coefficients
  as residuals.
* Extended Koopmans theorem (EKT) gives active ionization and attachment
  modes in metrics $d$ and $I-d$. The numerator for removal follows from
  the same contraction as the projected singles residual. The attachment
  numerator is the complementary part of the active Fock matrix. The code
  orthogonalizes each metric symmetrically and completes null directions
  with semicanonical orbitals. T and SXD estimates and the Jacobi updates
  use these modes. Iterative updates use Pulay mixing.
* `singular_pt=0.01` enables the optional T-pair projection. For discarded
  eigenmodes $Q$ of $\Gamma/2=2A-A_{\mathrm{ex}}$ the code solves
  $Q(Dt+V)=0$ within $Q$ for each
  virtual pair, with positive excitation denominator operator $D$. Inverting
  $D$ before projection would change this result. The other modes are
  iterated. See the [projection scheme of Datta, Kong and Nooijen](https://doi.org/10.1063/1.3592494)
  and the manual's SingularPT discussion. U projects onto retained modes of
  $I-d\otimes I-I\otimes d+A$. The configurable default `u_threshold=0.05`
  reproduces the U amplitudes printed for H7. In H7 the threshold 0.01
  retains two more modes near 0.028. The [T and U threshold
  scans](M5_MR_EOM_WICK.md#t-and-u-retain-different-pair-spaces)
  distinguish these metrics and bracket the U cutoff near 0.05.
* The h-v step enforces Hermiticity and eightfold spatial ERI symmetry.
  T-ending sequences average the two directions, including 3h1p and 1h1p.
  After SXD the excitation direction supplies the latter blocks. The
  unused two-virtual excitation block is completed from the exchange
  block before vertex averaging. The U step takes the symmetrized SXD
  operator as input. These choices are based on stage-resolved numerical
  comparisons. Only permitted counts of alpha and beta holes, active
  occupations and virtual particles enter the determinant list. The MRCI
  routines assemble the restricted Hamiltonian and $S^2$. Since $S^2$
  preserves each spatial occupation, the code diagonalizes its connected
  blocks separately and places the CAS columns first in the sparse spin
  projector.

### Direct four-body traces

Explicit rank-four storage scales as $O(n^8)$. `_mr_eom_traces.py`
reduces tensor storage to $O(n^6)$ by contracting spectators before the
four-body matrix would be assembled. In vacuum order the only rank-four
term of the double commutator is $[C_3,Y_2]_4$, where $C_3=[H,Y]_3$.
Exactly one line joins the two factors. The code antisymmetrizes
$C_{pqr,xst}Y_{xu,vw}$ over both sets of external labels and subtracts
the reversed product. It sums conserved spin assignments, merges dummy
permutations and uses global spin reversal for scalar operators. A
virtual-only excitation line cannot serve as a density spectator. All
support tests use exact zeros.

Write $D=d\wedge d/2$, $L=\lambda_2$ and let $V$ denote the rank-four
coefficient. Define $A=V\mathbin{\lrcorner}D$ and
$B=V\mathbin{\lrcorner}L$, where each contraction sums ordered spectator
subsets once. The lower KM terms follow by counting spectator partitions.

$$
\Delta K_2=A+B,\qquad
\Delta K_1=(A/3+B)\mathbin{\lrcorner}d,\qquad
\Delta K_0=A\cdot D/6+(A+B/2)\cdot L.
$$

The SXD normal exponential also needs the disconnected four-body
part of $Y_2^2$. The same traces apply with zero internal lines. Its
rank-three contraction uses a one-body spectator on one of the two
factors or a sparse product of the two factors with a shared spectator.
The additional commutator uses the resulting vacuum three-body term.
Tests compare these terms separately with explicit four-electron
matrices on nonsymmetric random operators and compare complete T, SXD
and U amplitudes, effective integrals and spectra on molecular references.

### A perturbative singles convention

[The perturbative paper, Eqs. (6)–(19)](https://doi.org/10.1080/00268976.2021.1939185)
gives first-order doubles, followed by the singles residual evaluated with
those doubles. `ccpt_singles="ekt"` applies the EKT-IP term in Eq. (10)
to the per-spin active residual. `ccpt_singles="orca7"` (default) also
adds $r_{aw}/(F_{ww}-\epsilon_a)$ for active holes, with $F_{ww}$ evaluated
in natural orbitals. Both choices use the same inactive singles and doubles.
Degenerate natural occupation blocks are semicanonicalized. A vanishing
denominator raises an error.

For H3 the active amplitude magnitude with EKT alone is 0.0009222092.
Adding the Fock term gives 0.0022793227, consistent with ORCA's 0.002279.
The inactive amplitude is 0.0004977451 in both calculations. The added
term reproduces the printed singles norms and T energies across the
perturbative benchmark. The T† stage treats the two-virtual T residual as
decoupled even for CCPT or SingularPT and clears the reverse block before
SXD. The 3p1h and 4p coefficients retain bare integrals. The extra active
term and decoupling choices are empirical compatibility conventions.
The comparison cannot determine their origin inside ORCA.

### Mixed doubles and the order of the occupied indices

The [Lechner et al. supplement, page 2](https://doi.org/10.6084/m9.figshare.14784359.v1)
gives the EKT-IP formula for mixed active–inactive T doubles in Eqs. (1)–(2).
Its Eq. (3) writes the spin-flip and spectator amplitudes as equal. The
operator definitions in [the article, Eq. (14)](https://doi.org/10.1080/00268976.2021.1939185)
order their occupied indices differently. With an active hole $t$, inactive
hole $i$, active particle $u$ and virtual $a$, the code uses the same
EKT-IP/EA denominators for X and D, and separate transformed matrix
elements $\tilde H_{au,ti}$ and $\tilde H_{au,it}$. Interchanging $t,i$
at fixed $a,u$ changes the numerator in general.

On H5 the CCPT magnitudes for $(a,u,t,i)=(3,2,2,1)$ in zero-based
indexing are 0.036860 and 0.014300 in the two orders printed by ORCA 7.
The separate-numerator calculation gives 0.03686049 and 0.01430001.
The same convention recovers all 48 printed SXD magnitudes on H5, H5-B
and H5-C to their displayed precision. A literal equality of the two
amplitudes in this convention fails that control. The supplement does
not specify the additional active singles term or the iterative SXD
residual. `tests/test_mr_eom_perturbative.py` also builds the charged
CAS(2,2) Hamiltonians on actual electron-removal and attachment vectors,
then solves the mixed T, X and D equations in a rotated MO basis without
using the production EKT eigenvectors.

## Validation and limitations

`benchmarks/data/mr_eom_orca7.json` holds 41 completed ORCA 7.0.0
comparisons (125 final roots) and six explicit failures. Geometries,
active spaces and commands are in `benchmarks/mr_eom.py`. All use STO-3G,
no RI and no frozen core. A replay reconstructs the conventional-integral
CASCI in the saved CASSCF MO basis, checks the reference within $10^{-9}$ Eh,
then solves the MR-EOM equations. H6-SA averages the two lowest singlets.
H7 uses CAS(3,3) and requests doublet and quartet roots. ORCA reduces some
root requests to the reference CSF count. The replay uses those actual counts.

| Sequence | Largest absolute difference in a final root |
| --- | ---: |
| T and T†, CC or CCPT, including H6 SingularPT | 0.0014 μEh |
| SXD, CCPT | 10.42 μEh |
| U, CCPT | 27.62 μEh |
| SXD, iterative | 336.67 μEh |
| U, iterative | 192.88 μEh |

For H3 and H4 all three iterative runs fail in ORCA 7.0.0 at the first
T residual evaluation with `BLAS-ERROR` and incompatible matrix dimensions.
Both have one virtual orbital. The perturbative runs terminate normally
on the same references. The sample does not establish a general cause.
The tests independently apply the PySCF full-CI Hamiltonian to embedded H4
eigenvectors, project back onto each manifold and check spin and energy.

### Distinguishing the H5 SXD residual from final diagonalization

H5 has one singly occupied active orbital. The ensemble comprises two
determinants, so higher active cumulants vanish. In
`benchmarks/mr_eom_fock.py` explicit fermion matrices on all 1,024 Fock
states construct $Y$ and $\{Y^2\}$. The code expands the inverse and the
right exponential directly and extracts two-body coefficients by nested
commutators and anticommutators. At a shared T† input Hamiltonian both
routes agree to $2\times10^{-11}$ Eh for the initial, solved and
print-derived SXD amplitudes. This control is independent of the production
KM algebra for the SXD step.

| H5 variant | Initial residual here / ORCA (Eh) | Minimum residual allowed by printed magnitudes (Eh) | EOM difference, solved / print-derived (μEh) |
| --- | --- | ---: | ---: |
| H5 | 0.037993216 / 0.037862688 | 0.000886269 | −192.87 / −0.237 |
| H5-B | 0.052812339 / 0.052430464 | 0.001280190 | −336.67 / −0.316 |
| H5-C | 0.025216348 / 0.025139976 | 0.000464213 | −71.83 / −0.060 |

The EKT guess norms match ORCA to its printed precision. For each geometry
ORCA prints the magnitudes of all 16 independent SXD amplitudes. The
perturbative table checks the mapping from printed labels to tensor indices.
At fixed T† the residual is quadratic in these amplitudes. Polarization
gives the linear and quadratic coefficients. The benchmark enumerates
all $2^{16}$ sign assignments and bounds the effect of rounding each
magnitude by $\pm5\times10^{-7}$. The signs from the nearby computed
solution minimize the resulting lower bound. The largest bound on a
rounding contribution is below $1.5\times10^{-6}$ Eh.

The data locate the principal discrepancy in the SXD amplitude equations.
One additional observation concerns only the single-active H5 series. Write
$Z_{aij}=Y^{aw}_{ij}$, $V_{aij}=\tilde H^{ij}_{aw}$, $X_{ai}=Z_{awi}$ and
$D_{ai}=Z_{aiw}$. At the print-derived amplitudes, define
$b=\frac12\sum_{aij}(2Z_{aij}-Z_{aji})V_{aij}$ and
$c=-\frac14\sum_{ai}X_{ai}V_{awi}$. The X and D residuals are close to
$(b+2c)X$ and $bD+cX$ on all three geometries. The benchmark reports
the remainders. The optional [SXD equations](M5_MR_EOM_SXD.md) also
resolve the S projection and test the pattern on independent systems.
The evidence rules out signs and print rounding alone for the shared
input. An additional approximation, a different equation convention or an
implementation difference could explain the remaining disagreement. A
specific ORCA defect has not been established.

### Larger unselected spaces

`benchmarks/data/mr_eom_traces_orca7.json` records 27 ORCA 7.0.0
attempts, 21 converged spectra and 75 final roots. H3 uses 6-311G, all
other systems use 6-31G. The water calculation freezes O 1s. The replay
checks the AO metric, CASCI reference, CSF counts, T energy and the
root ordering within each spin. All five T-CCPT cases and the iterative
H6-SA T calculation agree within $5\times10^{-10}$ Eh for every root.
The table gives the largest absolute difference among final roots in μEh.

| System | Correlated MOs | SXD-CCPT | U-CCPT | SXD-CC | U-CC |
| --- | ---: | ---: | ---: | ---: | ---: |
| H6 | 12 | 1.231 | 3.197 | failed | failed |
| H6-SA | 12 | 77.315 | 14.639 | 515.307 | 458.820 |
| H7 | 14 | 1.768 | 0.922 | — | failed |
| H8 | 16 | 1.426 | 3.968 | — | failed |
| H₂O | 12 | 2.952 | 2.584 | — | failed |
| H3 | 9 | — | — | — | 20.935 |
| H5 | 10 | — | — | — | 185.593 |
| H5-B | 10 | — | — | — | 347.780 |

The six failed jobs, including H6 T-CC, reached the 100-iteration limit
on the ORCA T step. The last printed residuals range from $1.33\times10^{-5}$
to $9.96\times10^{-3}$. Their input and residuals are reproducible from the
benchmark. They provide no converged energy comparison. A dash denotes
an unrequested combination.

The state-averaged H6 control isolates a stage-dependent difference.
In iterative T, the four CI roots agree to $4.1\times10^{-10}$ Eh.
The initial SXD doubles norm squared is 0.026552268426 in Electrolites
and 0.026552268 in the ORCA log. The first residuals are 0.023870362 and
0.023501698, respectively. The leading amplitude magnitude for
$(a,w,i,j)=(4,2,3,1)$ converges to 0.122961273 and 0.120415. The largest
CAS-block difference already reaches 875.99 μEh after SXD. This establishes
that the disagreement precedes U and the final CI diagonalization.

For perturbative SXD on the same orbitals, all 16 printed amplitude
magnitudes agree to $5\times10^{-7}$ and the CAS roots agree to
$5\times10^{-10}$ Eh. A 77.315 μEh difference remains in the third
singlet after final CI. Only a subset of the 192 amplitudes is printed.
The [multi-active control](M5_MR_EOM_WICK.md) changes only the
quadratic SXD operator for this CCPT input and brings the spectrum
within 0.6 nEh. This does not establish an ORCA defect.

In one replay on a Perlmutter CPU node with two BLAS threads, unselected
H8 T, SXD and U with CCPT took 6.04, 12.28 and 22.90 seconds respectively.
The full replay peaked at 1,335,404 KiB RSS. These measurements include
the effective Hamiltonian and spin-resolved eigensolves. They exclude
the original ORCA jobs. A separate determinant test enumerates the 116
selected strings of a 30-orbital, 26-electron U singlet sector. That
test exercises only class generation and spin projection.

### Selection controls

`benchmarks/data/mr_eom_selection_orca7.json` adds 20 normal ORCA 7.0.0
runs, including three unselected references. All 17 selection runs agree
on the density eigenvalues within $5.1\times10^{-9}$ and on the cumulative
percentages within $5.1\times10^{-7}$ percentage points. The 16 equal-window
solves have maximum absolute final-root errors of
0.0026 μEh for T|T† and 1.46 μEh for U-CCPT. The cases include singlet
state averaging, an open-shell doublet, independent truncation of either
window and a chemically frozen carbon 1s orbital.

* H6/6-31G at (0, 10) retains eight correlated MOs. Both this calculation
  and the unselected 12-MO calculation reproduce all T-CCPT roots within
  $5\times10^{-10}$ Eh.
* LiH/STO-3G at (0, 30) splits a degenerate pair in ORCA. The first two
  virtual eigenvalues both print as 0.00337563, with cumulative percentages
  23.581947 and 47.163894. ORCA keeps two of three virtuals. Electrolites
  keeps all three to preserve the full π subspace. Manually retaining one
  π component at either of two angles plus the σ virtual reproduces all
  four ORCA roots within $3\times10^{-10}$ Eh. At 50% both programs
  discard both π components. The 30% difference is a boundary convention.

Agreement for a selected window says little about **truncation error**.
For the deliberately severe cutoffs below, ORCA T|T†-CCPT gives these
changes in the lowest singlet relative to the same unselected reference.

| System | Core, virtual cutoffs (%) | Correlated MOs | Energy shift (mEh) |
| --- | ---: | ---: | ---: |
| H8/STO-3G | 20, 20 | 8 → 6 | +17.2074 |
| H6/6-31G | 0, 20 | 12 → 7 | +22.0172 |
| Distorted CH4/STO-3G, C 1s frozen | 45, 35 | 8 → 6 | +36.3583 |

Use a threshold series and inspect reference weights and state character
before drawing spectroscopic conclusions. Root order can change. The
replay reports index-wise differences without inferring state identities.

### Property and SOC controls

`benchmarks/data/mr_eom_properties_orca7.json` adds seven ORCA 7.0.0
runs with `soc dosoc true PrintLevel 3 end` in the MRCI block. Five use
T|T† and cover H6, H7, state-averaged H6, distorted CH3 and orbital-selected
CH4. The carbon systems freeze C 1s. In each case the replay compares
four state dipoles, two same-spin transitions, the printed SOC elements
and every mixed level. One phase per final eigenvector aligns both
transition moments. The SOC comparison uses element magnitudes because
the states can have different phase conventions.

| Largest absolute difference | T and T† | H6 U-CCPT | H6-SA SXD-CCPT |
| --- | ---: | ---: | ---: |
| State dipole component (a.u.) | 4.3e−8 | 3.35e−4 | 3.04e−4 |
| Electric transition moment component (a.u.) | 5.0e−6 | 2.97e−5 | 5.31e−5 |
| Magnetic transition moment component (a.u.) | 4.9e−6 | 5.18e−6 | 2.06e−5 |
| Oscillator strength | 9.1e−10 | 5.41e−6 | 5.84e−5 |
| Rotatory strength (10⁻⁴⁰ esu² cm²) | 4.8e−5 | 4.22e−5 | 1.07e−4 |
| SOC element magnitude (cm⁻¹) | 5.7e−4 | 3.94e−4 | 3.14e−4 |
| SOC level (cm⁻¹) | 1.3e−4 | 0.237 | 2.17 |

The larger deviations after SXD and U include differences already present
in the spin-free energies and eigenvectors. The T|T† comparison on CH4
helps separate units and origins. At the center of mass the computed
rotatory strengths are −3.244192 and 3.451104, compared with −3.24424
and 3.45115 in ORCA. Replacing the library conversion factor 471.443640
by 471.45 **in the diagnostic only** brings both within 0.0000051 of the
printed values. This observation is consistent with rounded constants.
The center of nuclear charge instead gives −3.286481 and 3.584400.

Using an equal average of all four root densities instead of the lowest
root increases the maximum discrepancy of the SOC element magnitudes
from 0.00050 to 0.02836 cm⁻¹ for CH4 and from 0.00056 to 0.35996 cm⁻¹
for CH3. Independent tests build the transition densities by removing
one electron from each determinant. For the carbon systems they also
apply $S_-$ to each highest-weight state and contract every pair of
magnetic components directly. These matrices agree within $10^{-10}$
cm⁻¹ with the spin tensor construction in QDPT.

### Reproduction

```sh
python -m pytest -q tests/test_mr_eom*.py
python benchmarks/mr_eom.py
python benchmarks/mr_eom_fock.py
python benchmarks/mr_eom_selection.py
python benchmarks/mr_eom_properties.py
python benchmarks/mr_eom_traces.py
python -m benchmarks.mr_eom_traces --algebra spatial --sxd-equations orca7
python -m benchmarks.mr_eom_spatial
```

For new ORCA jobs use a fresh scratch directory. Run `python benchmarks/mr_eom.py
--inputs DIR`, then `orca case.inp > case.out 2>&1` inside each case
directory. For normal terminations also run `orca_2mkl case -molden`.
`python benchmarks/mr_eom.py --extract DIR --data new.json` validates
the version, inputs, common orbitals and root ordering. Compare with
`python benchmarks/mr_eom.py --data new.json`.
The same three commands work with `mr_eom_selection.py` for the selection
archive. The smaller systems reuse the unselected orbitals from
`mr_eom_orca7.json`. H8, H6/6-31G and CH4 have separate unselected jobs
in the selection archive. `mr_eom_properties.py` accepts the same flags
and reuses both archives except for its own CH3 orbitals.
`mr_eom_traces.py` also accepts these flags and uses an independent
archive with all its orbitals included.

The implementation currently excludes transformed property operators,
gradients, custom excitation classes at U, complex orbitals and GPU
execution of the transformations. There is no large-molecule performance
claim. Excitation energies of nearly degenerate roots can be sensitive to
the reference orbitals, thresholds and the SXD residual convention.

# H09 · Multireference EOM-CC and EOM-CCPT

**Partial coverage.** The CPU solver computes all three transformation
sequences on a solved real, restricted molecular CASCI or CASSCF reference.
It is designed for small systems and for checking amplitude equations. The
cost of explicitly representing the four-body algebra currently limits the
correlated space to 2–7 spatial orbitals. The largest observed difference in a
final root against ORCA 7.0.0 is 337 μEh for iterative SXD. The section on
the H5 controls separates the residual and diagonalization effects.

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
for the first triplet. The keys of `roots» are spin **S**, so the request
above asks for three singlets and one triplet. Roots follow request order
and increasing energy within each spin. `excitation_ev» uses the lowest
returned energy as its origin. `states» holds normalized eigenvectors and
weights by (inactive holes, virtual particles). `codes» packs the alpha
occupations into the low bits, followed by beta occupations.
`constant», `h1» and `eri» give the final vacuum-normal effective Hamiltonian,
with `eri» in chemists' order.

The levels follow [ORCA 7, section 3.23, Tables 3.70 and 3.71](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mreom.html).
Every space includes the CAS, 1h and 1p classes.

| `level» | Transformations | Other classes |
| --- | --- | --- |
| `"T"» | T, T† | 2h, 1h1p, 2h1p |
| `"SXD"» | T, T†, S+X+D | 2h |
| `"U"» (default) | T, T†, S+X+D, U | None |

`ccpt=False» iterates T, SXD and U as applicable. `ccpt=True» estimates T
and SXD perturbatively and still iterates U. A perturbative step reports
the residual of its estimate, which can be appreciable. An iterative step
must satisfy `tol» (default $10^{-8}$ Eh) within `max_cycle» (100) or the
calculation raises. A state average uses `mc.weights» and the full determinant
arrays in `mc.ci». All requested EOM spins share the same amplitudes.
`frozen» counts leading doubly occupied MOs. Their Coulomb and exchange
potential and energy are included exactly. The code checks orthogonality,
normalization, the active CI eigenvectors and the CAS energy against the
conventional-integral Hamiltonian.

## Operator and metric conventions

The implementation follows [Huntington's thesis, chapter 3](https://uwspace.uwaterloo.ca/items/8e294187-eb41-43f8-8468-a1e8781952fd)
and the [MR-EOM study of the transformation sequences](https://doi.org/10.1021/acs.jctc.5b00799).
Lowercase $i,j$ range over inactive and active orbitals together, $c,d$
over inactive orbitals, $w,x$ over active orbitals and $a,b$ over virtual
orbitals. Each generator uses spin-free amplitudes, stored in creation then
annihilation order. $W_{pqrs}$ stands for $(pr|qs)$.

* In `_mr_eom_algebra.py» ordered spin-orbital subsets encode antisymmetry.
  Spectator addition lifts vacuum coefficients to particle sectors 0–4.
  A triangular subtraction recovers vacuum coefficients from those matrices.
  Kutzelnigg–Mukherjee (KM) normal ordering contracts spectators with the
  spin-averaged ensemble RDMs. The one-spin density is $d=\gamma/2$ and the
  opposite-spin pair density is $A_{pqrs}=(2\Gamma_{pqrs}+\Gamma_{pqsr})/6$.
  Cumulants above order two are discarded. Four-body storage grows as
  $O(n^8)$, even though blocking by spin saves space.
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
* `singular_pt=0.01» enables the optional T-pair projection. For discarded
  eigenmodes $Q$ of $A$ the code solves $Q(Dt+V)=0$ within $Q$ for each
  virtual pair, with positive excitation denominator operator $D$. Inverting
  $D$ before projection would change this result. The other modes are
  iterated. See the [projection scheme of Datta, Kong and Nooijen](https://doi.org/10.1063/1.3592494)
  and the manual's SingularPT discussion. U projects onto retained modes of
  $I-d\otimes I-I\otimes d+A$. The configurable default `u_threshold=0.05»
  reproduces the U amplitudes printed for H7. In H7 the threshold 0.01
  retains two more modes near 0.028. The data do not fix a unique cutoff.
* The h-v step enforces Hermiticity and eightfold spatial ERI symmetry.
  T-ending sequences average the two directions, including 3h1p and 1h1p.
  After SXD the excitation direction supplies the latter blocks. The
  unused two-virtual excitation block is completed from the exchange
  block before vertex averaging. The U step takes the symmetrized SXD
  operator as input. These choices are based on stage-resolved numerical
  comparisons. The MRCI determinant routines assemble the restricted
  Hamiltonian and $S^2$. Dense spin projection gives the requested
  eigenvectors without an energy penalty.

### A perturbative singles convention

[The perturbative paper, Eqs. (6)–(19)](https://doi.org/10.1080/00268976.2021.1939185)
gives first-order doubles, followed by the singles residual evaluated with
those doubles. `ccpt_singles="ekt"» applies the EKT-IP term in Eq. (10)
to the per-spin active residual. `ccpt_singles="orca7"» (default) also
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

## Validation and limitations

`benchmarks/data/mr_eom_orca7.json» holds 41 completed ORCA 7.0.0
comparisons (125 final roots) and six explicit failures. Geometries,
active spaces and commands are in `benchmarks/mr_eom.py». All use STO-3G,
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
T residual evaluation with `BLAS-ERROR» and incompatible matrix dimensions.
Both have one virtual orbital. The perturbative runs terminate normally
on the same references. The sample does not establish a general cause.
The tests independently apply the PySCF full-CI Hamiltonian to embedded H4
eigenvectors, project back onto each manifold and check spin and energy.

### Distinguishing the H5 SXD residual from final diagonalization

H5 has one singly occupied active orbital. The ensemble comprises two
determinants, so higher active cumulants vanish. In
`benchmarks/mr_eom_fock.py» explicit fermion matrices on all 1,024 Fock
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
the remainders. This empirical pattern does not enter the solver.
The evidence rules out signs and print rounding alone for the shared
input. An additional approximation, a different equation convention or an
implementation difference could explain the remaining disagreement. A
specific ORCA defect has not been established.

### Reproduction

```sh
python -m pytest -q tests/test_mr_eom.py
python benchmarks/mr_eom.py
python benchmarks/mr_eom_fock.py
```

For new ORCA jobs use a fresh scratch directory. Run `python benchmarks/mr_eom.py
--inputs DIR», then `orca case.inp > case.out 2>&1» inside each case
directory. For normal terminations also run `orca_2mkl case -molden».
`python benchmarks/mr_eom.py --extract DIR --data new.json» validates
the version, inputs, common orbitals and root ordering. Compare with
`python benchmarks/mr_eom.py --data new.json».

The implementation currently excludes transition properties, gradients,
spin–orbit coupling, custom excitation classes, complex orbitals and GPU
execution of the transformations. There is no large-molecule performance
claim. Excitation energies of nearly degenerate roots can be sensitive to
the reference orbitals, thresholds and the SXD residual convention.

# Magnetic anisotropy of one and several centers

[I10](Electrolites_Next_Development_Plan.md): `electrolites.aniso` derives
pseudospin Hamiltonians, crystal-field parameters and static magnetic
properties from spin–orbit energies and the matrices of spin and orbital
angular momentum. It covers the main functions of SINGLE_ANISO and
POLY_ANISO in ORCA 7. The input can come from [CAS QDPT](M2_CAS_QDPT.md) or
from arrays. All steps are small dense linear algebra on the CPU.

## One center

```python
import numpy as np
from electrolites import aniso, qdpt

r = qdpt.casci(mf, 5, 7, {1.5: 7, .5: 1})          # any qdpt.Interaction
m = aniso.SpinOrbitModel.from_qdpt(r)
# or: aniso.SpinOrbitModel(energies_cm, spin, orbital)       (n,), (3,n,n), (3,n,n)
# or: aniso.SpinOrbitModel.from_hamiltonian(h_cm, spin, orbital)

p = aniso.pseudospin(m, first=0, size=2)           # ground Kramers doublet
print(p.main_values, p.axes, p.g_sign, p.g_matrix)
q = aniso.pseudospin(m, first=4, size=4)           # S~ = 3/2
print(q.zfs().D_cm, q.zfs().E_cm, q.stevens(), q.moment_stevens())

term = aniso.SpinOrbitModel.term_from_qdpt(r, 1.5) # spin-free quartets
cf = aniso.crystal_field(term, 3, kind='L', axes=p.axes)
print(cf.stevens(), cf.rank_weights(), cf.rank_levels([2, 4]), cf.deviation)

x = m.response(5., [0, 0, 1.], zj=-.1)             # 5 K, 1 T, zJ in cm^-1
print(x.moment_mu_b, x.susceptibility_cm3_mol, x.torque)
print(m.chi_t(np.arange(2., 301.)), m.powder(2., 7.))
print(aniso.blocking_barrier(m, [2, 2, 2, 2]).reversal())
```

Energies, couplings and $`zJ`$ are in cm⁻¹, fields in T, temperatures in K,
moments in $`\mu_B`$, positions in bohr, susceptibilities in cgs cm³/mol.

### Pseudospin

The magnetic moment is $`\boldsymbol\mu=-\mathbf A`$ with
$`\mathbf A=\mathbf L+g_e\mathbf S`$. Choose $`N=2\tilde S+1`$ consecutive
states that do not divide a degenerate level.

1. The eigenvectors of $`\mathrm{Tr}(A_\alpha A_\beta)`$ in this space are the main
   magnetic axes, with
   $`g_\alpha^2=3\,\mathrm{Tr}(A_\alpha^2)/[\tilde S(\tilde S+1)(2\tilde S+1)]`$.
   Z is the most distinct value: the largest one, or the smallest one if the
   upper two are closer to each other. The axes are right-handed. The largest
   component of X and of Z is positive.
2. The states $`|\tilde S,M\rangle`$ diagonalize $`A_Z`$, with $`M=\tilde S`$
   for the largest eigenvalue, so $`g_Z>0`$.
3. The relative phases make $`\langle M|A_X|M-1\rangle`$ real and positive.
   If this element vanishes, $`i\langle M|A_Y|M-1\rangle`$ is used. Both rules
   agree with time reversal, $`T|M\rangle=(-1)^{\tilde S-M}|-M\rangle`$ up to a
   common phase. In a non-Kramers doublet both elements vanish. Then the
   tunnel splitting is written as $`+\Delta\tilde S_X`$. `defined` marks phases
   that no operator determines, for example in an exactly axial Ising doublet.

`g_sign` is the sign of $`g_Xg_Yg_Z`$, from the invariant
$`\mathrm{Im\,Tr}(A_X[A_Y,A_Z])`$. It is positive for a free spin, and 0 if a
main value vanishes. ORCA prints the sign for $`\boldsymbol\mu`$, which is the opposite.
`operator` replaces $`\mathbf A`$ by `'spin'`, `'orbital'` or `'total'` (L + S).
`axes` replaces the main axes by a given rotation (axes in columns).
`deviation` is the relative norm of the defining operator that is not linear
in $`\tilde{\mathbf S}`$. Inspect it before using a pure $`g`$ tensor.

### Operators

`stevens(s, k, q)` is the Hermitian extended Stevens operator $`O_k^q`$, with
cosine components for q ≥ 0 and sine components for q < 0. Its classical limit is
$`p_{k|q|}(z,r^2)`$ times the real or imaginary part of $`(x+iy)^{|q|}`$, where
$`p`$ is $`\partial_z^{|q|}P_k`$ scaled to coprime integer coefficients. This
reproduces the operators of Abragam and Bleaney and the normalization of Ryabov
and of Rudowicz and Chung. Examples are $`O_2^0=3S_z^2-S(S+1)`$,
$`O_2^1=(S_zS_x+S_xS_z)/2`$ and $`O_2^2=S_x^2-S_y^2`$. All ranks up to
$`2\tilde S`$ are available. The matrices come from the eigenvectors of
$`\sum_a[S_a,[S_a,\cdot]]`$, with eigenvalue $`k(k+1)`$.

Every matrix has the unique expansion $`H=\sum_{kq}B_k^qO_k^q`$. For a
time-reversal invariant multiplet the Hamiltonian has even ranks only
(`stevens`) and $`\mathbf A`$ has odd ranks only (`moment_stevens`).
`normalization='ito'` gives the coefficients for the operators of Chibotaru
and Ungur, $`B(\mathrm{Stevens})=K_{kq}B(\mathrm{ITO})`$ with `ito_ratio(k, q)`.
The D tensor is the rank-two part, $`\tilde{\mathbf S}\cdot\mathbf D\cdot\tilde{\mathbf S}`$,
with $`D=\tfrac32D_{zz}`$ and $`E=\tfrac12(D_{xx}-D_{yy})`$ in the laboratory frame.

### Crystal field

`crystal_field(model, j)` is the same analysis for a J multiplet defined by
$`\mathbf L+\mathbf S`$, or for the spin-free term L defined by $`\mathbf L`$.
The parameters multiply operator equivalents in the pseudospin. They include the
Stevens factors $`\theta_k`$, so $`A_k^q\langle r^k\rangle=B_k^q/\theta_k`$.
`rank_weights` is the share of each rank in the variance of the levels. This is
an exact partition, and differs from the empirical weights that ORCA prints.

### Magnetization and intermolecular field

`response` uses the canonical ensemble for
$`H=H_0+\mu_B\mathbf B\cdot\mathbf A-zJ\,\mathbf s\cdot\mathbf S`$ with
$`\mathbf s=\langle\mathbf S\rangle`$ solved by a damped Newton iteration. The
free energy per molecule contains $`+\tfrac12zJ s^2`$, and
$`\mathbf M=-\partial F/\partial\mathbf B`$. With the isothermal response
$`R_{XY}=-\partial\langle X\rangle/\partial h_Y`$ of the noninteracting system,

```math
\frac{\partial\mathbf M}{\partial\mathbf B}=\mu_B\left[R_{AA}+zJ\,R_{AS}(1-zJ\,R_{SS})^{-1}R_{SA}\right].
```

A positive $`zJ`$ that orders the spins at the given state raises an error.
Below the ordering temperature a field selects one branch. `powder` averages
$`\mathbf n\cdot\mathbf M(B\mathbf n)`$ and its field derivative on a Lebedev
grid. Increase `order` to check convergence.

### Blocking barrier

`blocking_barrier` diagonalizes $`\mu_Z`$ in each listed multiplet and returns
all matrix elements $`(|\mu_X|+|\mu_Y|+|\mu_Z|)/3`$, `reversal()` between the
opposite states of each multiplet, and the splitting of each multiplet. This
is a qualitative picture, not a relaxation rate.

## Several centers

```python
a = aniso.Center(m, nstates=4, position=[0, 0, 0])        # bohr
b = aniso.Center(m.rotated(c2), nstates=4, position=[0, 0, 6.])
J = aniso.exchange_tensor(-2., dm=[.1, 0, .3])
d = aniso.couple([a, b], [(0, 1, J)], dipolar=True)       # a SpinOrbitModel
print(d.energies_cm, aniso.pseudospin(d, 0, 2).main_values, d.chi_t([2., 300.]))
fit = aniso.fit_lines([a, b], [(0, 1, 0)], temperatures, chi_t, guess=[[-1.], [1.]])
```

```math
H=\sum_iH_i-\sum_{ij}\mathbf S_i\cdot\mathbf J_{ij}\cdot\mathbf S_j
+\sum_{i<j}\frac{\mu_B^2}{r^3}\left[\mathbf A_i\cdot\mathbf A_j-3(\mathbf A_i\cdot\mathbf n)(\mathbf A_j\cdot\mathbf n)\right]
```

- The $`\mathbf S_i`$ are the ab initio spin matrices in the lowest `nstates` states
  (Lines model). J is a number, three diagonal values or a 3×3 tensor.
  `exchange_tensor` adds Ising terms $`-J(\mathbf n_1\cdot\mathbf S_1)(\mathbf n_2\cdot\mathbf S_2)`$
  and the Dzyaloshinskii–Moriya term $`+\mathbf d\cdot(\mathbf S_1\times\mathbf S_2)`$.
- The [broken-symmetry fit](M3_MULTICENTER_EXCHANGE.md) uses
  $`-2J\,\mathbf S_i\cdot\mathbf S_j`$. Multiply its J by 2 for this module.
- `Center(exchange=...)` accepts other local operators, such as pseudospins.
- Dipolar coupling applies to all pairs. The moment of a center is a point dipole.
- `rotated(r)` creates a symmetry-equivalent center. Angular momenta are
  axial vectors, so an improper operation acts as $`\det(r)\,r`$.
- States above the exchange basis contribute as uncoupled centers: the
  response adds the full and subtracts the truncated local ensemble. The
  sum over uncoupled centers is then exact for every truncation.
- The product basis is dense, with a default limit of 4096 states.
- `fit_lines` fits one J per group, and optionally $`zJ`$, to zero-field
  $`\chi T`$. It is a local least-squares fit. Several signs of J can fit similar
  data, so give several guesses.

## Validation

`python -m pytest -q tests/test_aniso.py` runs 30 tests in about 15 s:

| Check | Agreement |
|---|---|
| 13 operators of ranks 2, 4 and 6 against published polynomials | 1e-10 relative |
| $`[S_a,[S_a,O]]=k(k+1)O`$ and orthogonality, S = 3/2 to 15 | 1e-9 |
| Spin Hamiltonians with rotated axes, S = 1 to 15/2, ranks 2 to 6, scrambled states | 1e-8 cm⁻¹, axes 1e-8 |
| Time reversal of the pseudospin, S = 3/2, 2, 7/2, with a rank-three moment | 1e-8 |
| Stevens factors of l = 3 (−2/45, 2/495, −4/3861) and ²F₅/₂ (−2/35, 2/315) from quadrature | 1e-9 cm⁻¹ |
| $`-\partial F/\partial B=M`$ and $`\partial M/\partial B`$, two steps, zJ = 0, −0.25, 0.05 | 1e-6 |
| Brillouin, Curie, Curie–Weiss and high-temperature limits | 1e-10 (closed forms) |
| Rotation of centers, fields and clusters | 1e-9 |
| Bleaney–Bowers, Landé intervals, dipolar D of a triplet | 1e-9 |
| Three centers (anisotropic, DM and Ising) against explicit Kronecker products | 1e-9 cm⁻¹ |
| Uncoupled sum rule with truncated bases | 1e-9 |
| Same moments, susceptibility, D and g as `qdpt` for CH₂ and H₂CN | 1e-9, D 1e-5 cm⁻¹ |

### ORCA 7.0.0

[benchmarks/aniso.py](../benchmarks/aniso.py) analyzes the same energies and
matrices as ORCA (its datafile, stored in
[aniso_orca7.json](../benchmarks/data/aniso_orca7.json) with all inputs):
distorted [CoCl₄]²⁻ (30 states), distorted [NiCl₄]²⁻ (22 states), Dy³⁺ in three
point charges ($`J=15/2`$, 16 states) and a Co–Ni pair with 4 × 3 states.

| Quantity | Maximum relative difference |
|---|---:|
| Main g values of 13 multiplets | 7e-9 |
| Zero-field $`B_k^q`$ (S̃ = 3/2 and 1) | 2e-9 |
| Crystal-field $`B_k^q`$, L = 3 (Co, Ni) and J = 15/2 to rank 12 (Dy) | 1.3e-8 |
| Reversal elements of the ground doublet | 8e-10 |
| $`\chi T`$, 50 to 300 K, zJ = 0 and −0.12 cm⁻¹ | 6.5e-6 |
| Powder magnetization, 1 to 7 T, 2 and 5 K | 8e-7 |
| Torque | 1.3e-6 |
| Pair, Lines and dipolar coupling: g, $`\chi T`$ (also zJ = −0.2), powder M | 7.8e-10, 6.5e-6, 6e-7 |

The $`\chi T`$ difference is a constant factor of 1.0000064 at every
temperature, as expected from a rounded unit constant.

Differences in convention or result:

- ORCA defines the pseudospin of a J multiplet by the magnetic moment. The
  Dy comparison uses `pseudospin(model, 0, 16)`. With L + S the operator
  deviates less from an ideal J (0.0017 against 0.019) and $`B_2^0`$ changes
  from −6.165 to −6.035 cm⁻¹. The levels are identical.
- The moment matrices in the ORCA datafile are $`-(\mathbf L+2\mathbf S)`$. The
  commutator $`[L_a,S_b]`$ of the extracted L vanishes to 1e-13 with g = 2
  and is 0.03 with 2.00232. We use $`g_e`$ for our own input.
- With zJ ≠ 0 the ORCA magnetization uses $`n_\alpha\langle S_\alpha\rangle`$
  in place of $`\langle S_\alpha\rangle`$, with $`\mathbf n`$ the field direction.
  This model reproduces the moments along two field directions (2 K, 1 to 7 T)
  to 1.2e-6 μB, while the full mean field differs by up to 0.028 μB. The weighted model is not rotationally invariant.
  It also disagrees with the zero-field zJ susceptibility of ORCA, which matches ours.
- The printed magnetization vectors of ORCA are $`n_\alpha M_\alpha`$, not
  $`M_\alpha`$. The component along the field and the torque use the full vector.
- ORCA 7 prints Stevens coefficients of the moment with five inconsistent
  $`K^2`$ factors: (k, |q|) = (5, 3) 3.75 instead of 8.75, (7, 7) 107.25
  instead of 53.625, (11, 4) 9009 instead of 18018, (11, 5) 321.75 instead
  of 160.875 and (11, 6) 911.625 instead of 1823.25. Its ITO coefficients agree
  with ours for these components. EasySpin, which ORCA cites for the
  operators, gives our values. Zero-field and crystal-field parameters
  (even ranks to 12) are not affected.
- The normalization table of EasySpin has 725700 for (9, 1) and (9, 2), where
  the coprime rule gives 725760. All other entries to rank 12 agree.
- With NCUT below the number of local states, POLY_ANISO treats the
  remaining states approximately, which changes the powder moment by 2e-5.
  The reference uses ERAT 1.0. Its LIN9 input stops with a Fortran format
  error, so the full 3×3 coupling is only tested against Kronecker products.

## Limits

- Results inherit the state truncation and gauge origin of the input. A
  picture change of the operators is not considered.
- [Magnetic relaxation](M3_MAGRELAX.md) additionally needs spin–phonon
  vertices. The static model omits diamagnetic and biquadratic terms and
  exchange beyond bilinear products of local vector operators.
- The local states of a cluster do not respond to the neighbors. For orbital
  momenta give each center its own origin.
- Not included: rotation of axes to crystallographic abc coordinates, plots,
  and fits to magnetization data.
- Not tested: complete lanthanide complexes with ligands, more than three
  centers, large product spaces (24 states in the tests), and comparison with experiment.

## Sources

- Pseudospin and ITO: [Chibotaru and Ungur, J. Chem. Phys. 137, 064112 (2012)](https://doi.org/10.1063/1.4739763).
  The text was not accessible. The definitions here follow the ORCA 7 manual
  and output, and the identities tested above.
- Operators: [Ryabov, J. Magn. Reson. 140, 141 (1999)](https://doi.org/10.1006/jmre.1999.1783),
  [Rudowicz and Chung, J. Phys.: Condens. Matter 16, 5825 (2004)](https://doi.org/10.1088/0953-8984/16/32/018),
  through the [EasySpin source](https://github.com/StollLab/EasySpin/blob/main/easyspin/stev.m).
  Abragam and Bleaney, Electron Paramagnetic Resonance of Transition Ions, table 16.
- Exchange with orbital momentum: [Lines, J. Chem. Phys. 55, 2977 (1971)](https://doi.org/10.1063/1.1676524).
- ORCA 7.0 manual, sections 5.33 and 5.34.

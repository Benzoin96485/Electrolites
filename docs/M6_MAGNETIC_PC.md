# Nuclear magnetic dipole operators with scalar relativity (B02)

`efg_hfc.hfc` computes the **spin contribution** to the hyperfine coupling
(HFC) tensor for an open-shell scalar-relativistic HF or KS reference.
`magnetic_pc.magnetic_operators` gives the spin and nucleus-orbit (NOC)
matrices independently of any density. The separate
[spin-free X2C Coulomb model](M6_X2C_COULOMB.md) includes orbital
relaxation and the explicit Coulomb response in RHF/UHF energies and
open-shell spin hyperfine tensors.

```python
from pyscf import gto, scf
from electrolites import efg_hfc, magnetic_pc
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', unit='Bohr',
            basis='cc-pvdz-dk', spin=1, nucmod=gto.mole.dyall_nuc_mod)
mf = scalar_relativistic(scf.UHF(mol), 'x2c').run()
site = efg_hfc.hfc(mf, atoms=[0])[0]
print(site['A'], site['A_iso'], site['A_dip'], site['A_antisym'])  # MHz
spin, noc = magnetic_pc.magnetic_operators(mf.with_x2c, 0)          # bohr^-3
frozen = efg_hfc.hfc(mf, [0], picture_change=1)[0]
point = efg_hfc.hfc(mf, [0], magnetization='point')[0]
```

Use the [scalar Hamiltonian wrapper](M6_DKH_ZORA.md) before SCF.
The new keywords belong to that wrapper's property path. Ordinary
nonrelativistic HFC retains its point-dipole convention and integral backend.

| Hamiltonian | Default `picture_change` | Other choices |
|---|---|---|
| `nr` | 0, bare | |
| `dkh1` | 1, free-particle transformation | 0 |
| `dkh2` | 2, both terms linear in the magnetic field and first order in the electric potential | 1, 0 |
| `x2c` | 2, derivative of the spin-free one-electron X2C Hamiltonian | 1, fixed projection, or 0 |
| `zora` | 1, linear magnetic perturbation of the ZORA kinetic operator | 0 |

Selecting zero leaves the relativistic density and orbitals in place.
`magnetization='charge'` uses the site's nuclear charge distribution.
`'point'` chooses a point dipole, and a positive number specifies an
independent Gaussian magnetization exponent in bohr⁻². Either override
leaves the electric potential and SCF unchanged. `magnetization_zeta`
records the exponent, with zero for a point dipole. Matching the Gaussian
charge and magnetization radii is a model choice. Finite charge alone does
not specify the physical magnetization radius.

## Tensor conventions

The spin matrices $T_{ab}$ have shape `(3,3,nao,nao)` indexed by
electron spin $a$, nuclear spin $b$, bra and ket. The complex Hermitian
`noc` matrices $J_b$ have shape `(3,nao,nao)`. The bare Dirac coupling per
nuclear direction, with $\alpha^2 g_N m_e/(2m_p)$ removed, is
$J_b\,1+\tfrac12\sum_a\sigma_a T_{ab}$. This uses the Dirac value $g_e=2$.
In the nonrelativistic point limit $J_b=L_{N,b}/r_N^3$ and
$T_{ab}=(\partial_a\partial_b-\delta_{ab}\nabla^2)r_N^{-1}$, including its
$8\pi\delta(\mathbf r_N)/3$ isotropic term.

The high-level MHz conversion follows [the existing HFC convention](M1_EFG_HFC_BS.md)
with the positive free-electron $g_e$ from `pyscf.data.nist` and $2S=$ `mol.spin`.

$$
 H_\mathrm{spin}=\mathbf S^\top A\mathbf I,\qquad
 A_{ab}=\frac{P_N}{2S}\operatorname{Tr}[(D_\alpha-D_\beta)T_{ab}],\qquad
 P_N=\alpha^2\frac{g_e}{2}\frac{g_N m_e}{2m_p}\frac{E_h}{h}\,10^{-6}.
$$

Using the same $g_e/2$ multiplier as in the nonrelativistic code is a units
and reporting convention. There is no field-dependent anomalous-moment
calculation here. `g_factors` still overrides the nuclear factor by site or
element. The result uses real collinear alpha/beta densities. For a closed
shell use the matrix API directly.

A relativistic spin operator combines Fermi contact (FC) and spin dipole
(SD). The labels in the output denote projections of the final tensor.
`A_iso` is its trace divided by three, `A_dip` its symmetric traceless part,
`principal_dip` the eigenvalues of that part, and `A_antisym` the remaining
antisymmetric component. All three reconstruct `A`. `rho_spin` is the
untransformed AO spin density sampled by the selected magnetization,
including the finite-width average if requested. In general
$A_\mathrm{iso}\ne P_N\,8\pi\rho_\mathrm{spin}/(6S)$ after picture change.
Use the electric contact-density operator from `scalar_rel` for electric
finite-nucleus response.

## Operator construction

For a dipole at $N$, let $\mathbf r=\mathbf r_e-\mathbf R_N$,
$G=1/r$ or $\mathrm{erf}(\sqrt\zeta r)/r$, and $\mathbf F=-\nabla_e G$.
The nuclear vector potential per unit moment in direction $b$ is
$\mathbf e_b\times\mathbf F$ in Coulomb gauge. This definition uses only
displacements from $N$. In an RKB (restricted kinetic balance) basis the
upper-to-lower block contains
$(\boldsymbol\sigma\cdot\mathbf A)(\boldsymbol\sigma\cdot\mathbf p)$
with $\mathbf p=-i\nabla$. Introduce

$$
 B_{ab,ij}=\langle i|F_a\partial_b|j\rangle
 =\langle\partial_a i|G|\partial_b j\rangle+
   \langle i|G|\partial_a\partial_b j\rangle .
$$

The two terms are libcint `int1e_iprinvip` and the AO transpose of
`int1e_ipiprinv`. The derivative acts on the **ket** in $B$. The Pauli
identity gives the two input blocks

$$
 M_{ab}=B_{ab}-\delta_{ab}\sum_k B_{kk},\qquad
 N_b=-\tfrac i2 \sum_{uv}\epsilon_{buv} B_{uv}.
$$

The factor $1/2$ in $N$ yields the NOC normalization used above.
The opposite Dirac block uses the Hermitian adjoint. In the bare limit
$T=M+M^\dagger$ and $J=N+N^\dagger$ component by component. At finite $c$
the two blocks must remain separate until transformed.

### DKH and X2C

Both use the uncontracted scalar Hamiltonian and its orthonormal momentum
basis, then recontract. Let $P=(2T_\mathrm{kin})^{1/2}$ be diagonal and
$W=\mathbf p\cdot V\mathbf p$ the scalar electric block. Per component put
$D'= \left(\begin{smallmatrix}0&L\\L^\dagger&0\end{smallmatrix}\right)$
with $L=2c M P^{-1}$ or $2c N P^{-1}$. The factor $P^{-1}$ comes from
the normalized small basis $\boldsymbol\sigma\cdot\mathbf p/P$.

**DKH.** With $E=c\sqrt{P^2+c^2}$, $a=\sqrt{(E+c^2)/(2E)}$ and
$b=ca/(E+c^2)$ the first-order result is
$aL P b + \mathrm{h.c.}$. Define

$$
 O_V=bWP^{-1}a-aVPb,\qquad O_A=aLa-PbL^\dagger Pb,\qquad
 (Y_X)_{ij}=\frac{(O_X)_{ij}}{E_i+E_j}.
$$

DKH2 adds $\tfrac12(Y_V O_A^\dagger+Y_A O_V^\dagger+\mathrm{h.c.})$.
Both mixed terms are essential. This differentiates the free-particle
Foldy–Wouthuysen DKH2 Hamiltonian with the electric spin-orbit part of
$W$ suppressed. It follows the linear terms in
[Wysocki and Park, pp. 7–13, Eqs. 9, 24–26 and 29–42](https://arxiv.org/pdf/2309.09349)
([published article](https://doi.org/10.1063/5.0208851)).
Terms quadratic in $\mathbf A$ are outside the first derivative.

**X2C.** Diagonalize
$D=\left(\begin{smallmatrix} V & cP\\cP & P^{-1}WP^{-1}-2c^2\end{smallmatrix}\right)$.
Positive-energy eigenvectors give
$X=C_{S+}C_{L+}^{-1}, R=(1+X^\dagger X)^{-1/2}$ and $U=(R,XR)^\top$
where the two blocks are stacked vertically. Order 1 is $U^\dagger D'U$,
the projection in [Autschbach, pp. 6–8, Eqs. 11–15](https://www.osti.gov/servlets/purl/2479711)
([published article](https://doi.org/10.1021/acs.jctc.6b01014)).
Order 2 differentiates $U^\dagger D U$. The code shares the positive-energy
solver and derivative with the electric operators. Only negative-to-positive
mixing enters the derivative of $X$.

$$
 X'=(C_{S-}-XC_{L-})\,Q\,C_{L+}^{-1},\qquad
 Q_{ij}=\frac{(C_-^\dagger D'C_+)_{ij}}{e_{j+}-e_{i-}} .
$$

For $1+X^\dagger X=q\,\mathrm{diag}(s^2)\,q^\dagger$ the divided difference
in $R'$ is $-1/[s_i s_j(s_i+s_j)]$, including at degeneracies. This is
the spin-free $W_0$ specialization of [Franzke and Yu, pp. 7–12, Eqs. 7–16
and 22–37](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/61634d19a3d2c9720cd27beb/original/hyperfine-coupling-constants-in-local-exact-two-component-theory.pdf)
([published article](https://doi.org/10.1021/acs.jctc.1c01027)).
In a full uncontracted one-electron eigenstate the two extra $U'$ terms
cancel in expectation. Interacting SCF densities need not have this property.

### ZORA

In the Pauli kinetic energy
$\tfrac12\boldsymbol\sigma\cdot\mathbf p\,K\,\boldsymbol\sigma\cdot\mathbf p$,
$K=2c^2/(2c^2-\widetilde V)$, apply minimal coupling on both sides and
retain the linear term. It replaces $B_{ab}$ by
$\langle i|F_a K\partial_b|j\rangle$. This keeps the weak form and
requires no numerical derivative of $K$.
See [ORCA 7 §2.13.3, Eq. 2.56](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/relativistic.html)
and [Autschbach, p. 8](https://www.osti.gov/servlets/purl/2479711).
The bare term is analytic. The $K-1$ correction uses the SCF grid and its
`model`, `sap` or `nuclear` denominator potential. Check grid convergence
for steep functions. Nuclear charge smearing in ZORA is supported by the
Electrolites potential. ORCA 7's documented finite-nucleus switch applies
to DKH and X2C. Scaled ZORA orbital energies are independent of this operator.

## Scope

* All-electron molecular scalar Hamiltonians only. Molecular `one_centre=True`
  requires `picture_change=0`. A single atom supports its full local block.
  There is no DLU treatment. Native PySCF X2C wrappers have a different
  decoupling API and are rejected by the HFC path.
* This is the spin contribution in [ORCA 7 §5.23.2, Eqs. 5.133–138](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).
  The separate [DKH hyperfine response](M6_DKH_HFC.md) contracts the
  NOC matrix with a spin-orbit response density to obtain `A_orb`.
  There is no diamagnetic gauge correction, external uniform field,
  two-electron picture change or many-reference SOC state mixing. No
  gauge-invariance claim is made for an incomplete response tensor.
* [Analytic spin-tensor nuclear derivatives](M6_MAGNETIC_PC_GRAD.md)
  include orbital relaxation, decoupling and moving probe terms. The
  antisymmetric part is differentiated before taking tensor projections.
* CPU and GPU use the same host libcint integrals. ZORA grid coordinates,
  AO evaluation and potential values are also formed on the host. The
  helper's NumPy or CuPy backend performs the eigensolves, quadrature
  contractions, picture change, recontraction and density traces.
  `magnetic_operators` retains backend arrays. `hfc` returns host records.

## Independent checks

* For a bent HeH₂⁺ test with an intentionally small $c=5.7$, integrate the
  Pauli product $(\boldsymbol\sigma\cdot\mathbf A)
  (\boldsymbol\sigma\cdot\mathbf p)/2$ on a nuclear-centred radial and
  Lebedev grid. Solve the full complex generalized Dirac problem in the
  nonorthogonal basis $(\phi, \boldsymbol\sigma\cdot\mathbf p\,\phi/(2c))$.
  The polar factor of the positive large block fixes its gauge. DKH uses a
  sum over all free negative-energy states in that basis. Five-point field
  differences at 0.002 and 0.0005 reproduce the spin and NOC combination to
  $2\,10^{-9}$ absolute plus $10^{-9}$ relative for both point and Gaussian
  nuclei. The checks also cover simultaneous rotation and translation.
* At $c=800,1600$ the relative deviations of both operators from the
  nonrelativistic integrals decrease by a factor of four. The bare spin
  trace is $8\pi$ times the contact matrix. A normalized Gaussian
  magnetization averages an $s$ primitive with exponent $a$ by the factor
  $[\zeta/(\zeta+2a)]^{3/2}$.
* For a point $1s$ hydrogenic state the spin-free and Dirac problems
  coincide. The diagonal spin value is
  $8Z^3/[3\gamma(2\gamma-1)]$ with $\gamma=\sqrt{1-Z^2/c^2}$
  ([Autschbach, p. 11, Eqs. 16–17](https://www.osti.gov/servlets/purl/2479711)).
  For $Z=10,20,40$ the relative errors with 37 even-tempered $s$ functions
  are 6.95, 8.55 and 19.81 ppm, respectively. A converged energy alone is
  a poor test of the magnetic integral. At $Z=40$ with 21 functions the
  energy has already reached nearly six significant figures and the
  relative coupling error is still 0.00447.
* The ZORA tests integrate a single Gaussian orbital independently by
  adaptive radial quadrature for point and finite charge distributions.
  For three Gaussian nuclei they compare the production molecular grid
  to the complete Pauli integral on a single-origin grid. At 180 radial
  and 590 angular points per atom the maximum absolute difference is
  below $5\,10^{-8}$ bohr⁻³.
* A100 checks compare UHF and UKS SCF, bare densities, all nine spin
  components, the complex NOC matrices and the MHz results on host and
  device, including a Gaussian nuclear model.

## ORCA 7.0.0 comparisons

The [benchmark](../benchmarks/magnetic_pc.py) generates all 44 inputs and
can read new outputs. The [small reference file](../benchmarks/data/magnetic_pc_orca7.json)
contains the energy and the independent tensor elements. Each ORCA control
sets `PPP=1000000` to keep print rounding small. The values compared are
**$A/P_N$ in bohr⁻³**, with $2S=1$ and $c=137.0359895$. The large printed
MHz numbers in these control runs have no isotopic meaning.

For Na, NH₂ and PH₂ the calculations use all-electron UHF, conventional
integrals, uncontracted cc-pVDZ-DK, explicit picture-change order and the
same geometry in bohr. The molecular comparison uses the symmetric part
in the input Cartesian frame. For Na ZORA the potential contains only
the nuclei (`ModelPot 1,0,0,0`). The table shows selected differences
(Electrolites minus ORCA) and the largest absolute SD difference.

| System and order | ΔE / Eh | Δiso / bohr⁻³ | max abs ΔSD / bohr⁻³ |
|---|---:|---:|---:|
| Na, ZORA | −2.1e−10 | +1.48e−7 | 1.0e−8 |
| NH₂, X2C 1 | −6.8e−11 | −2.76e−7 | 2.5e−8 |
| NH₂, X2C 2 Gaussian | −6.8e−11 | −2.76e−7 | 2.5e−8 |
| PH₂, X2C 2 | −2.5e−10 | +8.04e−7 | 3.7e−7 |
| NH₂, DKH1 | +6.0e−13 | −2.66e−7 | 3.33e−4 |
| NH₂, DKH2 | +2.8e−13 | −2.76e−7 | 2.23e−4 |
| PH₂, DKH1 | −2.2e−12 | +3.87e−7 | 5.41e−3 |
| PH₂, DKH2 | −3.4e−12 | −3.25e−8 | 3.63e−3 |

### Tracing the DKH spin-dipole difference

The SD discrepancy also appears in an exactly integrable one-electron
model. In each of Na¹⁰⁺ and Ga³⁰⁺ keep only one or two radial $p$ functions.
These are diagnostic subspaces of the atom, with no physical ground-state
claim. With a single primitive $p_z$ of exponent $a$, the nonrelativistic
parallel SD term is $16(2a)^{3/2}/(15\sqrt{\pi})$. Since $P^2=5a$ and
$W=6aV$, the DKH1 factor is $c^2/E$ and DKH2 further multiplies it by
$1+Vc^2/(10E^2)$. ORCA and the solver agree with the analytic values
to below $10^{-11}$ relative. A universal scale error cannot explain the
molecular discrepancy.

Next take two radial functions $\phi_a=N_a z\exp(-a r^2)$,
$N_a=2\sqrt{a}(2a/\pi)^{3/4}$. For $d=a+b$ and $q=N_aN_b$, direct
Gaussian integration yields

$$
 S_{ab}=\frac{q\pi^{3/2}}{2d^{5/2}},\quad
 T_{ab}=\frac{5ab}{d} S_{ab},\quad
 V_{ab}=-\frac{2\pi Z q}{3d^2},\quad
 W_{ab}=V_{ab}(d+8ab/d).
$$

Here $a,b$ label radial functions. The upper-to-lower spin block in this
RKB basis, with the electron spin normalization already taken out, gives

$$
 (M_\mathrm{iso})_{ab}=\frac{4\pi q(b-a)}{9d^2},\qquad
 (M_{zz})_{ab}=\frac{8\pi q b}{15d^2},\qquad
 M_\mathrm{SD}=M_{zz}-M_\mathrm{iso}.
$$

The numerator $b$ arises because $\partial_z$ acts on the ket. The
benchmark builds a $4\times4$ generalized RKB problem directly from these
matrices, independently of libcint and the molecular solver. It also reports
a diagnostic obtained by replacing just $M_\mathrm{SD}$ by its radial
transpose **before** transforming. This changes it by
$4 M_\mathrm{iso}/5$. It vanishes for a single radial function and cancels
in the nonrelativistic sum of blocks.

| Test, exponents / bohr⁻² | Direct SD parallel | ORCA SD parallel | Transposed diagnostic |
|---|---:|---:|---:|
| Na¹⁰⁺ (12, 3), DKH1 | 31.09221920 | 31.08577964 | 31.08577964 |
| Na¹⁰⁺ (12, 3), DKH2 | 31.09036588 | 31.08490207 | 31.08490207 |
| Na¹⁰⁺ (12, 3), X2C 2 | 31.09036389 | 31.09036389 | 31.08490036 |
| Ga³⁰⁺ (120, 19), DKH1 | 766.58994727 | 765.35852258 | 765.35852258 |
| Ga³⁰⁺ (120, 19), DKH2 | 766.04524829 | 764.98979901 | 764.98979901 |
| Ga³⁰⁺ (120, 19), X2C 2 | 766.04123036 | 766.04123036 | 764.98667689 |

The energy and isotropic term agree throughout. For example Ga³⁰⁺ DKH2
gives −114.90158804413 Eh and −1.3193115979 bohr⁻³. The DKH SD data are
consistent with reversing the two radial labels on the traceless block.
In X2C the original ket derivative agrees. These observations establish
an operator-level difference for the tested ORCA version. They do not
determine the internal implementation or whether a different definition
was intentional. ORCA's output cites [Sandhoefer, Kossmann and Neese
(2013)](https://doi.org/10.1063/1.4792362). The
[full-text analysis and independent rotation checks](M6_MAGNETIC_PC_SANDHOEFER.md)
compare Table I and Appendices A.1 and B.1 with a direct projection and
a literal reading of B11. None implies the observed selective exchange
of two radial indices. The production path uses the directly verified
magnetic perturbation above. The alternate order is confined to diagnostic
benchmarks.

A separate test rotates every nucleus of a noncoplanar one-electron
model, keeping the basis and Hamiltonian fixed in the molecular frame.
The printed ORCA 7.0.0 relativistic spin tensors differ from their
rotated originals by up to 1.27e−5 bohr⁻³. The largest difference is
7.02e−11 for nonrelativistic ORCA and 5.80e−12 for the Electrolites
operators. The rotation test uses only the reported tensor components
and does not rely on interpreting B11.

### Reproduction

```sh
python -m pytest -q tests/test_magnetic_pc.py tests/test_magnetic_pc_gpu.py
python -m benchmarks.magnetic_pc
python -m benchmarks.magnetic_pc_sandhoefer
python -m benchmarks.magnetic_pc --inputs "$SCRATCH/magnetic_pc"
# Run orca calc.inp > calc.out in each generated case on a compute node.
# To regenerate the checked-in numerical reference file after inspecting the outputs
python -m benchmarks.magnetic_pc --collect "$SCRATCH/magnetic_pc"
```

The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/relativistic.html)
describes DKH, X2C, the property orders and the finite nucleus in
§§2.13.4–5 and 2.13.7–8.

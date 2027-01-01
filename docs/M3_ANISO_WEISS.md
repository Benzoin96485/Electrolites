# Molecular fields and ordered phases

`electrolites.aniso_weiss` extends the [static response](M3_ANISO.md)
to anisotropic exchange between sublattices. Each entry represents one
quantum manifold per magnetic cell. It can itself be an exactly
diagonalized finite cluster. Neighbor sums include the coordination
number and by default couple **spin** expectations in a common Cartesian
frame. Use `operator='moment'` to couple the physical magnetic moments
in μB instead. The order parameters, including `spin` and `spin_modes`,
then refer to these moments. See [periodic dipolar interactions](M3_ANISO_DIPOLAR_LATTICE.md).
The external field couples to the full magnetic moment. Input quantities
are cm⁻¹, T and K. A positive scalar exchange favors parallel spins.

The ORCA 7 [SINGLE_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
and [POLY_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
interfaces specify `ZJPR` as a scalar average intermolecular exchange in
cm⁻¹ acting on the spin and entering the magnetic properties. The
sublattice model, stability analysis, phase search and response at a
chosen ordered solution are independent extensions. The
[native controls](#native-field-reversal) isolate the scope of scalar
feedback in those interfaces.

## Example

```python
import numpy as np
from electrolites import aniso, aniso_weiss as aw

s = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
m = aniso.SpinOrbitModel([0., 0.], s, (2.-aniso.GE)*s)
pair = aw.Weiss.from_pairs([m, m], [(0, 1, [-2., -1.9, -2.5])])
soft = pair.critical_temperature(.2, 2.)
print(soft.temperature, soft.spin_modes, soft.projector)
for field in (.5, 1., 1.25):
    phases = pair.search(.05, [0., 0., field])
    r = phases.lowest
    print(field, r.spin, r.moment_mu_b, r.free_energy_cm, r.stability)
    print(r.longitudinal_cm3_mol([0., 0., 1.]))
```

For one site use `aw.Weiss(m, zj_cm)` with a scalar, three diagonal
values or a symmetric tensor. For several sites supply all blocks
with shape (site, site, xyz, xyz) and $J_{ji}=J_{ij}^T$. In
`from_pairs` list a bond once. The reverse block is generated
automatically. A block with $i=j$ represents interactions with other
cells on that same sublattice and is added once. The count of each
sublattice in this convention is one. To represent unequal multiplicities
list the required sites explicitly. Within a cell the single-manifold
energies are measured from their respective zero-field ground states.
Thermodynamic corrections that combine separate partition functions
with negative weights are excluded from this variational calculation.

## Self-consistency and stability

The method uses a product density matrix. The general variational
principle is described in [Arovas, Variational Density Matrix Method](https://phys.libretexts.org/Bookshelves/Thermodynamics_and_Statistical_Mechanics/Thermodynamics_and_Statistical_Mechanics_%28Arovas%29/07%3A_Mean_Field_Theory_of_Phase_Transitions/7.04%3A_Variational_Density_Matrix_Method).
[Johnston, Sec. II and the spin-flop analysis](https://arxiv.org/pdf/1701.05416#page=3)
discusses Heisenberg molecular fields with the single-ion quantum
Hamiltonian treated exactly. The expressions below follow from varying
the product functional and differentiating the fixed point with the
sign convention of this package.

Let $\mathbf A=\mathbf L+g_e\mathbf S$, $\mathbf b=\mu_B\mathbf B$ and
$\mathbf s_i=\mathrm{Tr}\,\rho_i\mathbf S_i$. For reciprocal neighbor
sums, the functional per cell is

$$
\mathcal F[\rho]=\sum_i\mathrm{Tr}\,\rho_i
(H_i^0+\mathbf b\cdot\mathbf A_i+k_BT\ln\rho_i)
-\tfrac12\mathbf s^T J\mathbf s.
$$

Varying normalized $\rho_i$ gives a Gibbs ensemble for
$H_i=H_i^0+\mathbf b\cdot\mathbf A_i-(J\mathbf s)_i\cdot\mathbf S_i$.
At a stationary point evaluate

$$
 F=-k_BT\sum_i\ln Z_i+\tfrac12\mathbf s^T J\mathbf s,
 \quad S/k_B=-\sum_{i,n} p_{in}\ln p_{in},
 \quad U=F+TS.
$$

The half correction counts each interaction once. The moment is
$-\sum_i\langle\mathbf A_i\rangle$ in $\mu_B$. `entropy_kb` and
`internal_energy_cm` include all entries in the cell. Uniform
susceptibility is cgs cm³/mol of cells. Tests check the stationary
functional against direct minimization over the density matrices of
two doublets with an antisymmetric component of the exchange. Independent
finite differences of $F(T,\mathbf B)$ check the entropy and moment.
Finite differences of the moment check the tensor.

Define the isothermal response $R_{XY}=-\partial\langle X\rangle/\partial y$
for an additive $yY$ in the site Hamiltonian. The implementation
uses the thermal divided difference, with the degenerate limit for all
matrix elements inside an equal-energy block. Write $R=R_{SS}$ as a
block diagonal matrix, $P=R_{SA}$ stacked by site for a uniform field,
and $A=\sum_i R_{AA,i}$. The spin residual has Jacobian $I-RJ$.
`stationary` solves this residual by a hybrid Newton iteration, then
checks its infinity norm independently of the optimizer's exit flag.

At fixed spin, the Hessian of the local constrained free energy is
$R^{-1}$ on its support. Thus, writing $D=\sqrt R$, the product
functional has stability matrix

$$
 C=I-DJD.
$$

Its eigenvalues distinguish a negative curvature, a soft mode within
$10^{-8}$ and a strictly positive local minimum. The null space of
$R$ contributes unit eigenvalues. A large *negative* eigenvalue
of $DJD$ can destabilize simple fixed-point iteration even though the
free energy is locally stable. The differential response along a
stationary branch follows by implicit differentiation,

$$
 \chi/(\mu_B\,c_{\rm mol})
 = A+P^T J(I-RJ)^{-1}P
 = A + P^T JP + (DJP)^T C^{-1}(DJP).
$$

Here $c_{\rm mol}$ converts $\mu_B/\mathrm T$ to cm³/mol.
For a soft eigenvector $v$, allow only field directions $n$ satisfying
$v^T DJP n=0$. `regular_projector` identifies these directions.
The inverse acts on the regular subspace. `longitudinal_cm3_mol(n)`
rejects an incompatible direction and `susceptibility_cm3_mol` requires
a regular full tensor. Both reject an unstable root. A staggered mode
can decouple from the uniform field. A spontaneously magnetized
isotropic spin has soft rotations with a regular longitudinal response.
At a phase crossing a branch derivative excludes discontinuous domain
switching.

## Phase search and limitations

* `stationary(T, field, spin=...)` follows a local root, including
  metastable or unstable states. Pass a nearby result's `spin` to
  continue a branch. Check `stability` and `residual`.
* `search` also starts from both signs of positive feedback modes at
  the free-site fields and at zero field. It records unique roots,
  `failed_seeds` and the lowest admissible solutions within
  `energy_tolerance_cm`. `lowest` is one representative of `tied`.
  For a symmetry orbit the finite list samples that orbit. Use
  `seeds=[...]` for other spin patterns. A finite search cannot
  certify a global minimum or all competing phases. Marginal roots
  need higher-order checks at a bifurcation.
* `instability(T)` diagonalizes $DJD$ at zero field and zero spin,
  checking the latter is a stationary state. `critical_temperature`
  locates a crossing of the largest eigenvalue through one in a bracket.
  The returned modes span the leading subspace in spin coordinates.
  Degenerate modes have a well-defined projector. This criterion locates
  loss of local stability, which can differ from a first-order crossing
  of two stable free energies.
* The model assumes positive temperatures, fixed neighbor sums and
  independent thermal sites. It omits collective fluctuations and spatial
  correlations between sites, tunneling dynamics, domain walls and
  demagnetization fields. Results depend on the chosen magnetic cell.
  The response describes thermal equilibrium within one branch.

## MnF₂ spin flop

[Eremenko et al., p. 746](https://jetp.ras.ru/cgi-bin/dn/e_062_04_0746.pdf#page=1)
quote $H_E=54$ T, $H_A\simeq0.8$ T and a longitudinal magnetization
jump near 9.5 T. [Johnston, Fig. 9 and accompanying discussion](https://arxiv.org/pdf/1505.00498#page=17)
describes $S=5/2$, $g\simeq2$ and an ordering temperature of 67 K.
The benchmark represents the quoted fields with two opposite
sublattices. With $u=g\mu_B/S$, take $J_{12}=-uH_E I$ and
$J_{11}=J_{22}=uH_A \hat z\hat z^T$. This effective axial field
neglects the basal-plane fourth-order term and detailed origins of
the anisotropy.

For rigid sublattice moments and axial applied field $B$, let the two
spins have common longitudinal component $-Sx$ and opposite transverse
components of magnitude $S\sqrt{1-x^2}$. Dividing the canted energy by
$g\mu_B S$ gives $-H_E+(2H_E-H_A)x^2-2Bx$. The collinear state gives
$-H_E-H_A$. The crossing is at
$\sqrt{H_A(2H_E-H_A)}=9.26067$ T. The two thermal free energies at
2 K cross at 9.26067 T as well. The explicit phase search selects
the collinear branch at 8.7 T and a canted one at 10 T. The same model
predicts a linear ordering instability at 85.89 K, well above 67–68 K.
The calculation checks the low-temperature field scales and exhibits a
limitation of this two-parameter molecular-field estimate.

## Native field reversal

All numbers below are from ORCA 7.0.0. The observable is the final
`Total Magn. ... in this dir.` column of `MVEC` in $\mu_B$. Reversing
the field reverses both the physical magnetic moment and the unit
vector used in the longitudinal projection. With a unique equilibrium
and time-reversal symmetry at zero field the projection must be even.
This tests the total independently of the labeling convention for
the three component columns.

The first table uses the [CoH₂ CASSCF/SOC driver inputs](../benchmarks/data/aniso_weiss_drivers_orca7.json)
and the `single_*` [standalone decks](../benchmarks/data/aniso_weiss_orca7.json).
The 7-electron, 5-orbital active space has 10 quartet roots. `NCUT 40`
keeps the full spin–orbit space. The driver and utility agree for all
180 printed totals across three couplings, ten directions, three fields
and two temperatures. The six entries at 5 K and 0.1 T show the reversal
directly.

| `ZJPR` (cm⁻¹) | +z | −z |
|---:|---:|---:|
| +0.14 | 0.4254506 | 0.3630436 |
| −0.14 | 0.3630436 | 0.4254506 |
| 0 | 0.3917900 | 0.3917900 |

The second table uses the `poly_*`, `oct_*` and `dense_*`
[POLY_ANISO decks](../benchmarks/data/aniso_weiss_orca7.json).
Two type B doublets have isotropic $g=2$ and zero intracluster exchange.
At 0.5 K and 0.05 T the nominal ordering scale for positive 0.14 cm⁻¹
is only 0.101 K. There are no iteration warnings. In this isotropic
example the integrand should already be constant. `MAVE` grids (1,1),
(3,1) and (1,3) respectively contain 5, 3 and 17 printed nodes.
The same unequal totals occur for the pairs of x and y directions.

| `ZJPR` (cm⁻¹) | +z | −z | MAVE (1,1) | MAVE (3,1) | MAVE (1,3) |
|---:|---:|---:|---:|---:|---:|
| +0.14 | 0.1677345 | 0.1117223 | 0.1490637314 | 0.1677344586 | 0.1444344385 |
| −0.14 | 0.1117223 | 0.1677345 | 0.1303930041 | 0.1117222769 | 0.1304884929 |
| 0 | 0.1341411 | 0.1341411 | 0.1341411222 | 0.1341411222 | 0.1341411222 |

The [earlier two-direction diagnostic](M3_ANISO.md#validation)
identified agreement with a feedback field weighted by the components
of the applied direction. The new tests directly exchange field signs
and coupling signs, use mixed-sign oblique directions, vary the powder
grid on an isotropic system and compare the main driver with the
standalone tool. In the benchmark only, replace the physical fixed
$J=zJ I$ by $J(\mathbf n)=zJ\,\mathrm{diag}(n_x,n_y,n_z)$ for each
field direction. This substitution changes sign when $\mathbf n$ is
reversed. It is distinct from a projector $\mathbf n\mathbf n^T$,
which is even. For (1,1) powder the nodes are $\pm x,\pm y,+z$ with
weights $1/6,1/6,1/6,1/6,1/3$. Thus the diagnostic predicts
$(2M_+ + M_-)/3$ in the isotropic case. A full octant grid with the
three positive axes yields $M_+$.

Across the 12 standalone datasets without warnings this substitution
reproduces the longitudinal totals within $5.37\times10^{-7}\,\mu_B$
and powder averages within $1.38\times10^{-7}\,\mu_B$. The standard
fixed tensor can differ by 0.30517 $\mu_B$ on these total columns.
This is an empirical description of the tested output. It does not
establish how the program computes its feedback internally or apply to
zero-field susceptibility. The public physical solver keeps $J$ fixed.

### Strong coupling and convergence

For the two doublets write $x=M/2$ for the total polarization. Direct
Boltzmann summation gives

$$
 x=\tanh\frac{2\mu_B B+zJ x}{2k_B T},
 \qquad
 T\chi=\frac{C}{1-zJ/(2k_BT)},\qquad C\simeq0.75029167.
$$

The second expression describes the zero-spin stationary branch.
For +1.4 cm⁻¹ it loses stability at 1.007144 K. The native compact
table overflows at 1 K and the tensor gives −105.009934 cm³ K/mol.
The test checks the inverse temperature product through the pole.
The negative continuation below the instability does not describe
the equilibrium ordered susceptibility.

For the same setup the `strong_pos` and `strong_neg` runs give 36
and 42 explicit warnings of nonconvergence after 100 iterations. They
continue with the last iterate and end with exit 0 and the success
marker. At −1.4 cm⁻¹, 0.5 K and 0.05 T the reported powder value is
1.9274516722 $\mu_B$. The strictly monotone scalar residual above
gives 0.0445662183 $\mu_B$ with a fixed exchange. These two warned
runs are excluded from the directional accuracy comparison. Check
convergence messages per field, temperature and direction in addition
to the process status.

## Reproduction

```bash
python -m benchmarks.aniso_weiss
pytest -q tests/test_aniso_weiss.py
# Optional independent runs in fresh scratch directories
export ORCA_PATH=/absolute/path/to/orca
export PATH="$ORCA_PATH:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -s unlimited
python -m benchmarks.aniso_weiss --drivers "$MAIN"
python -m benchmarks.aniso_weiss --native "$RUN" \
    --co "$MAIN/single_zero/co.CASSCF.anisofile"
diff benchmarks/data/aniso_weiss_drivers_orca7.json "$MAIN"/aniso_weiss_drivers_orca7.json
diff benchmarks/data/aniso_weiss_orca7.json "$RUN"/aniso_weiss_orca7.json
```

The [benchmark](../benchmarks/aniso_weiss.py) creates independent
case directories. It runs `"$ORCA_PATH"/orca co.inp` and then, for
standalone tests, `"$ORCA_PATH"/otool_single_aniso <aniso.in` or
`"$ORCA_PATH"/otool_poly_aniso <aniso.in`. Redirect from a regular
file. It records the input, stdout, stderr and status in each
directory. Omitting `--co` runs the 11 POLY cases alone. If using
`--co` the program checks the electronic SHA-256 against the existing
[XFIE archive](../benchmarks/data/aniso_xfie_orca7.json).

Two complete independent replays on Linux x86-64 each comprised
three full drivers and fourteen standalone calculations (three
SINGLE and eleven POLY). The corresponding structured archives were
byte-identical across replays. All drivers had exit 0, the utility
success message and `ORCA TERMINATED NORMALLY`. Both standalone tools
printed v1.0.0 compiled 04-12-26. All fourteen standalone runs had
exit 0 and the corresponding `ANISO ENDED  OK` marker. Executable and
file digests are SHA-256.

| File | Digest |
|---|---|
| `orca` 7.0.0 | `db6779e0bfa077e30f5d056f956b305f29ba82f2e7c106499e2998271cf465d4` |
| `otool_single_aniso` | `3fabc336ac2a2c7c7187f23f407373adcc00c061ffe59d31fe08699eb72e8397` |
| `otool_poly_aniso` | `dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a` |
| All three `co.CASSCF.anisofile` | `b27359d96c33ba72ede08326960a2c09edab386734ba1b4e47028371104e7c7f` |

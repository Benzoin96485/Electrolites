# Native CEH-v2 charge response for DRACO

Use `charges='native-ceh'` for spin-resolved CEH-v2 Mulliken charges,
nuclear gradients, equilibrium Hessians, IR and static Raman response.
The [electronic model](../electrolites/ceh.py) solves a small generalized
eigenproblem on the host. It needs no xTB, tblite or DRACO process.
The [external CEH paths](M6_DRACO_OPEN_CEH.md) still use `charges='ceh'`.
EEQ remains the default.

## Data and use

Point `ELECTROLITES_TBLITE_DATA` at the original
[tblite 0.8.0 source archive from PyPI](https://pypi.org/project/tblite/0.8.0/#files)
and `ELECTROLITES_DRACO_DATA` at the
[DRACO 1.0.0 archive](M6_DRACO.md#getting-the-data). The charge-only
interface needs just the first. Each loader checks the SHA-256 digest.
No upstream code is run and no parameter tables are shipped. An
alternative is to populate the local cache explicitly.

```bash
python -m electrolites.gfn_data --download
python -m electrolites.draco_data --download
```

```python
from pyscf import gto, scf
from electrolites import ceh, draco, draco_hessian, moist_electric

mol = gto.M(atom='N .02 0 .10; H 0 .80 -.5; H .05 -.79 -.47',
            spin=1, basis='def2-svp', verbose=0)
q, pull = ceh.charges(mol.atom_charges(), mol.atom_coords(),
                      mol.charge, spin=mol.spin)
print(q, pull([1., 0., 0.]))    # nitrogen charge and its Cartesian derivative
mf = draco.attach(scf.UHF(mol), 'water', 'cpcm', charges='native-ceh')
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=350, direct_scf=False)
assert mf.converged
vib = draco_hessian.vibrational(mf)
print(vib['hessian'], vib['modes']['ir_intensity'])
ram = moist_electric.raman_response(mf)
print(ram['derivative'], ram['radius_response'])
```

For ECPs supply **elemental** atomic numbers to `ceh.charges`.
`Draco` does this automatically. Coordinates use bohr. The pullback
maps a charge gradient of shape `(N,)` to a Cartesian gradient of
shape `(N,3)`. `ceh.derivatives` takes the same inputs and returns
charges, Jacobian and Hessians with shapes `(N,)`, `(N,3*N)` and
`(N,3*N,3*N)` in e, e/bohr and e/bohr². For custom radius models use
`draco.Draco(parameters, charges=ceh.charges)`.

The native charge model supports isolated molecules with $1\le Z\le86$,
an integer charge and a signed PySCF spin imbalance. Both all-electron
and valence counts must have the right parity. Spin-polarized Ce
through Yb require an explicit f-in-core spin assignment and are
excluded. A charge model's element range does not imply the presence
of fitted radius parameters. The current model uses real spherical
s, p and d functions. Its occupation temperature is 4000 K.

[Analytic Hessians](M6_DRACO_HESSIAN.md) require iSwiG C-PCM or COSMO.
SMD uses the same analytic electrostatics plus a stencil on the
geometry-only CDS gradient in `draco_hessian.analyze`. For DROP use
the full gradient stencil. There is no inner charge displacement for
native CEH. In the [electric response](M6_DRACO_ELECTRIC.md), the
field perturbs the solute SCF. The empirical charge model responds
to geometry only. All these derivatives are local to fixed spin,
electronic state, neighbour lists and surface membership.

## Electronic model and sources

[Müller et al., J. Phys. Chem. A 128, 10723 (2024)](https://doi.org/10.1021/acs.jpca.4c06989)
describe the charge-extended Hückel method. The
[authors' preprint](https://doi.org/10.26434/chemrxiv-2024-h76ms)
gives the population and eigenproblem in Eqs. 1–2. This implementation
follows the tblite v0.8.0 [CEH-v2 parameters](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/ceh/ceh.f90),
[single-point procedure](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/ceh/singlepoint.f90)
and [charge controls](https://github.com/tblite/tblite/blob/v0.8.0/test/unit/test_ceh.f90).
The [parameter reader](../electrolites/_ceh_data.py) also uses the
STO-6G primitive data in `src/tblite/basis/slater.f90`. The response
below differentiates the molecular eigenproblem directly.

With $r_{ij}$ in bohr, CEH covalent distance $R_{ij}$ and normalized
electronegativities $\chi$, define

$$
g_{ij}(k)=\tfrac12\operatorname{erfc}[k(r_{ij}/R_{ij}-1)],\quad
N_i=\sum_{j\ne i} g_{ij}(3.15),\quad
D_i=\sum_{j\ne i}(\chi_j-\chi_i)g_{ij}(2.65).
$$

These counts use a 25 bohr cutoff and differ from the GFN2 count in
the radius formula. The shell level on atom $i$ is
$L_{il}=L^0_{il}+a_{il}N_i+b_{il}D_i$. With total charge $Q$ on
$n$ atoms, reference charges and potentials are

$$
q_i^0=c_iD_i+0.2Q/n,\qquad
\Gamma_{ij}=\bar U_{ij}/(1+r_{ij}\bar U_{ij}),\qquad
V_i=\sum_j\Gamma_{ij}q_j^0+w_i(q_i^0)^2.
$$

A bar denotes an arithmetic mean, with $r_{ii}=0$. In the CEH basis
the Hamiltonian is $H_{ab}=\bar L_{ab} k_{ab} T_{ab}-\bar V_{ab}S_{ab}$.
$S$ is the bare overlap. $T$ scales the bond-axis $\sigma,\pi,\delta$
channels by geometric means of the fitted factors. The spherical d
projectors use symmetric traceless Cartesian tensors, avoiding a
choice of transverse axes for linear molecules. On-site $k=1$ and
$T=S$. Solve $HC=SC\epsilon$, $C^T SC=I$. Separate Fermi levels
fix the two spin populations. With occupations $f_s$ the Mulliken
charge is the reference valence minus the atom's diagonal sum of
$PS=\sum_s C f_s C^{-1}$.

## Analytic response

Use the **central** basis $C$ to transform displaced $H$ and $S$.
Write $F=(C^T S C)^{-1}(C^T H C)$ with all derivatives below in this
basis. The central metric is the identity. For coordinates $u,v$,

$$
F_u=H_u-S_u\epsilon,\qquad
F_{uv}=H_{uv}-S_{uv}\epsilon-S_uF_v-S_vF_u.
$$

For one spin define $U_u=F_u-\mu_u I$ and
$\mu_u=\sum_i f'_i F_{u,ii}/\sum_i f'_i$. The first response of
the matrix occupation is the entrywise product $f[i,j] U_{u,ij}$,
where square brackets denote divided differences at the central
orbital energies. For a scalar weighted sum of charges the adjoint
contracts these factors once with the transformed population weights.
It propagates both the Hamiltonian and metric terms, including the
derivatives of the bond-axis projector.

The [second response](../electrolites/_ceh_response.py) first forms

$$
B_{ij}=f[i,j]F_{uv,ij}+
\sum_p f[i,p,j] (U_{u,ip}U_{v,pj}+U_{v,ip}U_{u,pj}).
$$

Subtract $f'_i\operatorname{tr}(B)/\sum_j f'_j$ from each diagonal
element to conserve this spin population. With all $f'_i=0$ the
chemical-potential corrections vanish. Repeated nodes use $f'$ or
$f''/2$. The first divided difference evaluates the occupation difference
through $-[f_i(1-f_j)+f_j(1-f_i)]\tanh[(\epsilon_i-\epsilon_j)/(2kT)]$.
This limits cancellation for nearly degenerate levels. The full
Cartesian response streams one second-derivative row at a time. The
dense second divided difference still costs cubic memory in the CEH
basis size. The gradient-only pullback does not build this tensor.

## Independent checks

The [CPU tests](../tests/test_draco_native_ceh.py) read seven GP3
charge vectors from the original tblite test suite and coordinates
from its bundled mstore. They cover H₂, LiH, SiH₄ and MB16-43 cases
01–04. Another [100-system set](../benchmarks/data/draco_native_ceh.json)
contains unrounded tblite 0.8.0 JSON charges at seven geometries per
system. Its 86 element probes exercise all parameter rows, with a
second lanthanide where needed for a singlet. Fourteen other systems
include NO, O₂⁻, CH₃I⁻ and quintet FeCl₂. The probes test implementation
coverage and make no claim of chemical accuracy for those geometries.

| Check against the independent charge files | Maximum absolute difference |
| --- | ---: |
| Central charge | 1.16e−10 e |
| Directional slope at 0.002 / 0.004 bohr | 6.03e−9 / 1.13e−8 e/bohr |
| Directional curvature at 0.002 / 0.004 bohr | 6.81e−6 / 1.75e−6 e/bohr² |

[ORCA 7.0.0 data](../benchmarks/data/draco_native_orca7.json) cover
11 molecules or spin states in both C-PCM water and SMD acetonitrile.
The 22 HF/def2-SVP comparisons use elemental Z also with the iodine ECP,
ORCA dielectric constants, `width_table='jpcb2005'`, a switching cutoff
of $10^{-7}$ and the ORCA starting orbitals for UHF. Every active
surface point count matched. The maximum CPU deviations were
4.85e−9 e in charges, 2.95e−8 bohr in radii, 1.02e−8 Eh in total energy,
1.35e−8 Eh in dielectric energy and 9.06e−10 Eh in SMD CDS energy.

The derivative check uses two five-point differences with six shared
ORCA MOREAD displacements for each of doublet and quartet NH₂, triplet
CH₂ and H₂O⁺ in each solvent. All 48 displacements stay on the target
occupied space. The saved five-decimal UHF guesses for offline replay
seed a new SCF. The table reports maximum absolute errors of analytic
projections against independently differenced energies with full
Molden guesses. The C-PCM response uses zero displaced evaluations.
Only the CDS term in SMD uses 36 gradient evaluations per triatomic.

| Energy source | Step in bohr | Slope in Eh/bohr | Curvature in Eh/bohr² |
| --- | ---: | ---: | ---: |
| ORCA, all eight | 0.004 | 2.28e−6 | 1.19e−3 |
| ORCA, all eight | 0.002 | 2.89e−7 | 5.05e−4 |
| ORCA, six NH₂ and CH₂ cases | 0.004 | 5.68e−9 | 7.07e−6 |
| ORCA, six NH₂ and CH₂ cases | 0.002 | 1.28e−8 | 1.64e−5 |
| Independent native SCFs, all eight | 0.004 | 7.60e−9 | 5.42e−6 |
| Independent native SCFs, all eight | 0.002 | 9.20e−9 | 9.21e−6 |

H₂O⁺ is sensitive to the [printed cavity data and electronic state](M6_DRACO_OPEN_CEH.md).
The ORCA comparison keeps those discrepancies visible. Neither ORCA
analytic CEH gradients nor ORCA CEH Hessians were assumed available.
The charge tests also compare adjoints to direct Jacobians, check
arbitrary rotations and use 64-digit arithmetic for coalescing levels.
Independent displaced SCF gradients, dipoles and polarizabilities test
the nuclear Hessian, dipole tensor and Raman tensor. Two A100 tests
compare these tensors and the polarizability to CPU results, with
absolute tolerance 2e−6 in atomic units. They use RHF water with
point ESP and C-PCM and UHF NH₂ with Gaussian ESP and COSMO. Both
tests use explicit illustrative DRACO coefficients and the fitted
CEH charge model.

## Reproduction

With both data archives, from the source tree, replay the saved controls.

```bash
python -m pytest -q tests/test_draco_native_ceh.py
python -m benchmarks.draco_native_ceh
python -m benchmarks.draco_native_orca      # add --gpu for GPU4PySCF
```

For regeneration supply local executable paths and unused scratch
directories. The ORCA run needs `orca_2mkl` beside the executable.
The first command regenerates just the charge files. The two ORCA
commands also perform the independent native SCF comparisons.

```bash
python -m benchmarks.draco_native_ceh --generate "$TBLITE" --data "$WORK/charges.json"
python -m benchmarks.draco_open_ceh "$WORK/centers" --orca "$ORCA" \
    --provider native --molden --tblite "$TBLITE"
python -m benchmarks.draco_open_ceh "$WORK/follow" --orca "$ORCA" \
    --provider native --molden --stencil --moread --order 4 --outer-step .001 \
    --select nh2 nh24 ch23 waterion
python -m benchmarks.draco_native_orca --export "$WORK/centers" "$WORK/follow" \
    --data "$WORK/orca.json"
```

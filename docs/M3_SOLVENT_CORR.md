# MP2 and double hybrids in a PCM reference field

`electrolites.solvent_corr` evaluates RI-MP2 or its spin-scaled
correction to a hybrid functional. [EDA-NOCV](M3_EDA_NOCV.md) uses
this driver for the adduct and each fragment in a
[double-hybrid decomposition](M3_EDA_DH.md). The reference may be in
vacuum or a self-consistent PCM reaction field. For canonical CCSD,
see [CCSD in solution](M3_CC_PCM.md) for both reference and correlated fields.

```python
from pyscf import gto, scf
from pyscf.solvent.pcm import PCM
from electrolites import solvent_corr

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
            basis='def2-svp', verbose=0)
pcm = PCM(mol).set(method='C-PCM', eps=78.3553)
mf = scf.RHF(mol).PCM(pcm).run(conv_tol=1e-11)
mp = solvent_corr.MP2(mf, frozen=1, auxbasis='def2-svp-ri').run()
print(mp.e_tot, mp.e_os, mp.e_ss, mp.gradient())
dh = solvent_corr.double_hybrid(mol, 'B2PLYP', pcm,
                                  ri_auxbasis='def2-svp-ri').run()
print(dh.e_tot, dh.make_rdm1(), dh.gradient(grid_response=True))
```

Supported references are conventional or density-fitted RHF/UHF
and RKS/UKS on the CPU or GPU. The PCM choices are C-PCM, COSMO,
IEF-PCM and SS(V)PE. [SMD](M3_RPA_PCM.md) adds its density-independent
CDS term once to the energy and gradient. Use the solvent object of the same backend
as the SCF. Frozen fields and open-shell restricted references are
unsupported. PySCF's one-electron shortcut bypasses the solvent,
so use `scf.uhf.UHF(mol)` explicitly for a one-electron reference.
For a GPU double hybrid pass `gpu=True`. Moving the KS quadrature
grid in a nuclear gradient is available on CPU and for
[supported GPU grids](M3_RPA_GRID.md) with `grid_response=True`.

The MP2 driver accepts `c_os` and `c_ss` and optionally one
[regularizer](M3_OOMP2.md), `kappa`, `sigma` or `sigma2`.
The `e_os` and `e_ss` results include the scale factors. The
double-hybrid EDA interface uses unregularized MP2 and an
independent auxiliary basis. For EDA in solution, pass the
original solvated KS object and the `double_hybrid` option.

## Reference field and derivatives

Write the electrostatic part of the linear continuum energy for the spin-summed AO density
$D$ as $G[D]=\tfrac12\varphi[D]^TQ\varphi[D]$. Here $Q$ is the
symmetrized surface response and $\varphi$ includes the nuclear
and electronic potentials. The density derivative $V[D]$ satisfies
$V[D+P]=V[D]+B[P]$ with a linear operator $B$. For SMD, the
following formulas use $G$ including CDS. Its density derivative vanishes.

The reference determinant has density $D_0$. We use the MP2
perturbation-to-energy scheme (PTE) in [Mewes, Herbert and Dreuw,
PCCP 19, 1647 (2017), option 1 and Fig. 1](https://www.asc.ohio-state.edu/herbert.44/reprints/PCCP_19_1644.pdf#page=4).
The field is equilibrated at $D_0$ only. MP2 uses those polarized
orbitals. This is the same choice as in the
[conventional MP2 control](M3_CAS_CPCM.md#perturbation-theory).
With separate spin scales and the analogous KS reference for
double hybrids, the energy is

$$E=E_\mathrm{SCF}^\mathrm{vac}[D_0]+G[D_0]
+c_\mathrm{os} E_\mathrm{os}^{(2)}+c_\mathrm{ss} E_\mathrm{ss}^{(2)}.$$

`in_field(mf)` puts $V[D_0]$ into the core Hamiltonian and
$G[D_0]-\mathrm{Tr}(D_0V[D_0])$ into the scalar energy. This
preserves the SCF energy and Fock matrix at $D_0$. The solvent
enters the orbital Hessian through $B$. The same RI fit and
coupled orbital equations used in the [response driver](M3_RPA.md)
act on MP2 pair derivatives. The reference determinant is stationary
for its own SCF energy, so the right hand side uses the MP2
correction alone.

`make_rdm1(relaxed=True)` includes the orbital response. For a
relaxed correlation density $P$, the explicit solvent part of the
nuclear derivative is

$$
\partial_x\left(G[D_0]+\mathrm{Tr}(P V[D_0])\right)
=g(D_0)+\tfrac12\{g(D_0+P)-g(D_0-P)\},
\qquad g(D)=\left.\partial_xG[D]\right|_D.
$$

This identity is exact for a quadratic $G$. It retains the cavity
derivatives of the underlying PCM gradient.

EDA-NOCV uses the solvated SCF densities in the vacuum functional
for its electrostatic, Pauli and orbital terms. Its extra interaction
term is $\Delta G=G_{AB}-\sum_X G_X$. The `solvent_components`
dictionary resolves this change into the promolecule, Pauli and
orbital steps. Counterpoise fragments retain the adduct's cavity
spheres, including those of ghost centers. Own-basis calculations
use each isolated fragment's cavity.

## Validation

`tests/test_solvent_corr.py` compares the field against explicit
Gaussian surface charges for restricted and unrestricted references.
It also checks the vacuum limit, coincident spin solutions, a
one-electron limit, two displacement steps for nuclear gradients
and two field steps for the B2PLYP dipole. The EDA test rebuilds
the fragment cavities and verifies that the interaction terms add
to the total. Additional static-field checks of the correlation
density are in `tests/test_eda_dh.py`.

`python -m benchmarks.solvent_corr` replays the ORCA 7.0.0 references
in `benchmarks/data/solvent_corr_orca7.json`. The corresponding
[ORCA manual section 3.10.3.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
lists the MP2 implementations that accept CPCM. The benchmark reconstructs
the ORCA surface with 110 points on H and 194 on N and O before
screening and uses the point-charge solute potential. Production
uses the supplied PCM surface. The benchmark uses the all-electron
def2-SVP basis, $\epsilon=78.3553$ for H₂O and NH₂, and the
ORCA water setting $\epsilon=80.151$ for the dimer. The MP2
energy control uses conventional PySCF MP2 in the converged field.
The κ-MP2 and B2PLYP controls use the released RI driver with
def2-SVP/C. The reported slopes use four displaced energy evaluations
in a fixed random direction.

The release replay gave these signed energy differences in Eh
(Electrolites minus ORCA). The shift subtracts the vacuum energy
of the same method from its solvated energy.

| System | Method | Vacuum | C-PCM | Shift |
| --- | --- | ---: | ---: | ---: |
| H₂O | MP2 | −8.4e−10 | −2.6e−10 | +5.8e−10 |
| H₂O | κ-MP2 | −8.2e−10 | −3.3e−10 | +4.9e−10 |
| H₂O | B2PLYP | −5.6e−7 | −6.2e−7 | −6.1e−8 |
| NH₂ | MP2 | −6.1e−10 | −1.6e−9 | −9.7e−10 |
| NH₂ | κ-MP2 | +3.2e−4 | +3.2e−4 | −6.2e−6 |
| NH₂ | B2PLYP | +1.7e−7 | +1.6e−7 | −9.9e−10 |

The open-shell κ-MP2 discrepancy already occurs in vacuum.
[Independent same-spin controls](M3_OOMP2.md) show that ORCA's
unrestricted κ correction breaks the closed-shell limit for water
and increases the magnitude of the triplet H₂ correlation energy
under damping. The exact ORCA expression remains unidentified.
Keep the NH₂ shift discrepancy visible when comparing solvents.

For the water dimer the interaction differences were +1.7e−10 Eh
at HF and −1.1e−7 Eh at PBE. The largest absolute component
differences were 1.2e−8 Eh for the HF solvent term and 6.2e−7 Eh
for the PBE orbital quadrature.

To regenerate these references, use `--inputs DIR` with a new
directory, run ORCA on `calc.inp` in each subdirectory and save
the corresponding `calc.out` and any `calc.engrad` files.
`--collect DIR` requires all fourteen normal terminations, the
eight requested gradients and the two complete EDA tables. It
writes a new JSON file under `DIR`. Existing inputs and archives
are protected against replacement.

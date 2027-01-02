# MP2 and double-hybrid static polarizability

The [roadmap](Electrolites_Next_Development_Plan.md) entry D04, static electric
part. `electrolites.mp2_polar` computes the analytic second derivative of the
density-fitted MP2 energy with respect to a uniform electric field. Supplying
`freq=` on an RHF or UHF reference opts into the separate
[frequency-dependent MP2 response](M3_MP2_DYNAMIC.md). Supplying `freq=`
on RKS or UKS with both `c_os` and `c_ss`, or on a completed `DoubleHybrid`,
selects the [adiabatic double-hybrid response](M3_DH_DYNAMIC.md).
Omitting it retains the static implementation below.
For a paired two-electron meta-GGA, a [jump in the virtual XC
potential](DLPNO_UKS_SECOND.md#paired-two-electron-meta-gga-limit)
precludes differentiating the MP2 energy denominators.

## Usage

```python
from pyscf import dft, gto, scf
from electrolites import mp2_polar
from electrolites.dhdft import PARAMETERS

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-tzvp")
mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-8)
r = mp2_polar.polarizability(mf, frozen=1, auxbasis="def2-tzvp-ri")
scs = mp2_polar.polarizability(mf, c_os=6/5, c_ss=1/3, frozen=1)

xc, c_os, c_ss = PARAMETERS["B2PLYP"]
ks = dft.RKS(mol, xc=xc).run(conv_tol=1e-11, conv_tol_grad=1e-8)
dh = mp2_polar.polarizability(ks, c_os=c_os, c_ss=c_ss, frozen=1)
```

Append `.to_gpu()` to the reference before `run` for the GPU. A finished
GPU4PySCF `DFMP2` or `DFUMP2` or an Electrolites `DoubleHybrid` can be passed
alone, as in `mp2_polar.polarizability(dh)`. It then supplies the scale
factors, frozen core and auxiliary basis.

The result holds `polarizability`, its parts `scf_polarizability` and
`corr_polarizability`, the relaxed `dipole` with the same two parts, `e_corr`,
`e_tot`, the relaxed correlation density `corr_dm` in the AO basis and the
largest residual of the response equations. All values are in atomic units.

| Item | Supported |
|---|---|
| Reference | real RHF, UHF, RKS and UKS with canonical orbitals, exact or density-fitted SCF, CPU and GPU |
| Double hybrids | LDA, GGA and τ meta-GGA parts with third libxc derivatives, global and range-separated exchange |
| Scaling | independent opposite-spin and same-spin factors |
| Frozen core | any occupied orbitals, for each spin if needed |
| Scalar ECPs | [RHF/UHF](M3_MP2_ECP_DYNAMIC.md) and [RKS/UKS](M3_DH_ECP_DYNAMIC.md) valence response at fixed core potentials |
| Not supported | ROHF, frozen virtual orbitals, spin–orbit ECPs, X2C, solvent, VV10, Laplacian functionals, periodic systems |

## Equations

The energy is $E = E_\mathrm{SCF} + c_\mathrm{os}E_\mathrm{os} + c_\mathrm{ss}E_\mathrm{ss}$
and the one-electron perturbation is $\mathbf F\cdot\mathbf r$. The
polarizability is $\alpha_{xy} = -\partial^2 E/\partial F_x\partial F_y$. The
SCF part is the usual coupled-perturbed result. The MP2 part follows from the
Lagrangian

```math
L = 2\langle\tilde t|K\rangle - \langle\tilde t|\hat\Delta t\rangle
  + 2\sum_{ai} z_{ai}F_{ai} + 2\sum_{fi} z_{fi}F_{fi},
\qquad K_{iajb} = \sum_P B^P_{ia}B^P_{jb},
```

where $i,j$ are active occupied, $f$ frozen and $a,b$ virtual orbitals. The
operator $\hat\Delta$ contains the occupied minus the virtual Fock matrix
blocks. For a closed shell
$\tilde t_{iajb} = (c_\mathrm{os}+c_\mathrm{ss})t_{iajb} - c_\mathrm{ss}t_{ibja}$.
For open shells, $\tilde t = c_\mathrm{os}t$ for the αβ pairs and
$\tilde t_{iajb} = \tfrac12 c_\mathrm{ss}(t_{iajb}-t_{ibja})$ for each
same-spin block. The Lagrangian is stationary in the amplitudes $t$. The
multipliers $z$ make it stationary in the orbitals $C\,e^{X}$ with
antisymmetric $X$. The blocks $X_{fi}$ keep the frozen orbitals canonical.

By the 2n+1 rule only first-order $X$ and $t$ are needed:

- $X^x$ from three coupled-perturbed SCF equations, and one Z-vector.
- $F^x = h^x + [F^0, X^x]$ with $h^x = r_x + G[D^x]$, and
  $\hat\Delta^0 t^x = W^x = K^x - \hat\Delta^x t$.

The mixed second derivative of $L$ is

```math
\begin{aligned}
L^{xy} ={}& 2\langle\tilde t^x|W^y\rangle
 + 2\sum_{iajbP}\tilde t_{iajb}\left(B^{P,x}_{ia}B^{P,y}_{jb}+B^{P,y}_{ia}B^{P,x}_{jb}\right)
 + \sum_{iaP}\Gamma^P_{ia}B^{P,xy}_{ia} + \mathrm{Tr}\,P F^{xy},\\
F^{xy} ={}& [h^x,X^y]+[h^y,X^x]+\tfrac12\left([[F^0,X^x],X^y]+[[F^0,X^y],X^x]\right)
 + G[D^{xy}] + k_\mathrm{xc}D^xD^y .
\end{aligned}
```

$P$ is the relaxed correlation density and $\Gamma$ the three-index density.
$B^{P,xy}$ and $D^{xy}$ are the second-order terms of $e^{X}$ at the products
of first-order $X$. For a double hybrid $G$ contains $f_\mathrm{xc}$ and
the scaled exact exchange, and the last term contracts the third XC derivative
with $D^x$, $D^y$ and $P$. No perturbed Z-vector and no second-order
coupled-perturbed equation is solved. The unperturbed blocks $F^x_{ij}$ and
$F^x_{ab}$ are kept in full, so degenerate orbitals cause no singularity. The
only new denominators are those between frozen and active occupied orbitals.
A gap below 1e-3 Eh there raises an error.

The formula is symmetric in $x$ and $y$ by construction. The symmetry of the
tensor is therefore no test of the implementation. The finite differences of
the relaxed dipole below are not symmetrized.

Some correlation functionals, such as r²SCAN, return nonfinite third
derivatives at grid points with an almost vanishing density. Such values are
set to zero if the total density is at most 1e-12. Otherwise an error is raised.
The same rule now applies to the
[first hyperpolarizability](M3_MULTIPOLE_RESPONSE.md).

## Validation

Finite fields. Water and NH₂ in 6-31G with a def2-SVP auxiliary basis, steps
of 1e-3 and 5e-4 a.u. with Richardson extrapolation. The
tests cover MP2, SCS and SOS scaling, UHF, different frozen orbitals for the
two spins, B2PLYP (RKS and UKS), an LDA and a TPSS double hybrid with UKS,
RSX-QIDH and PR2SCAN50.

| Check | Largest deviation (a.u.) |
|---|---:|
| Derivative of the relaxed dipole | below 1e-7 |
| Energy derivative against the relaxed dipole | below 1e-7 |
| Derivative of the relaxed dipole from PySCF `dfmp2_native` and `dfump2_native` | below 2e-7 |
| Relaxed dipole against the same PySCF code | below 1e-8 |

The PySCF code is an independent implementation of the energy and relaxed
density. Its Z-vector solver stops at a residual near 3e-7. The test refines
that solution. r²SCAN needs small fields. With steps of 2e-3 and 1e-3
the extrapolated derivative for NH₂ deviates by 1.1e-5, with 1e-4 and 5e-5 by 5e-9.

Further checks: zero scale factors give the SCF response, the two spin parts
add up, UHF equals RHF for a closed shell, batches of one orbital
change nothing, a rotated and translated molecule gives the rotated tensor,
the correlation part of one electron is zero and Li (²S) is isotropic. For
H₂O and HF at 100 and 200 Å the deviation from additivity falls as $R^{-3}$
and is below 1e-5 at 200 Å.

### ORCA 7.0.0

Largest absolute differences from
[eleven calculations](../benchmarks/data/mp2_polar_orca7.json) with exact
integrals in the SCF (NoRI, NoCOSX) and the same auxiliary basis. "fc" is a
frozen core. The KS references use different integration grids in the two codes.

| Case | Basis | SCF energy | MP2 energy | Relaxed dipole | SCF α | Total α | Isotropic MP2 part of α |
|---|---|---:|---:|---:|---:|---:|---:|
| H₂O RI-MP2 | def2-TZVP | 5.3e-11 | 3.0e-10 | 6.5e-9 | 1.4e-7 | 1.2e-7 | 0.3036 |
| H₂O RI-MP2 fc | aug-cc-pVDZ | 7.1e-12 | 1.9e-10 | 2.2e-8 | 1.7e-7 | 4.6e-7 | 1.0355 |
| H₂O SCS-MP2 fc | def2-TZVP | 5.3e-11 | 1.4e-10 | 6.5e-9 | 1.4e-7 | 5.0e-7 | 0.2937 |
| H₂CO RI-MP2 fc | def2-SVP | 8.8e-10 | 1.0e-8 | 1.2e-7 | 1.2e-6 | 1.6e-6 | 0.1715 |
| NH₂ UHF RI-MP2 | def2-SVP | 5.4e-10 | 4.4e-10 | 2.9e-8 | 9.6e-8 | 8.9e-8 | 0.0860 |
| NH₂ UHF RI-MP2 fc | def2-TZVP | 4.2e-10 | 2.9e-10 | 3.4e-8 | 1.1e-7 | 8.1e-7 | 0.2302 |
| H₂O B2PLYP fc | def2-TZVP | 2.7e-7 | 4.4e-8 | 4.0e-6 | 2.1e-5 | 1.9e-5 | 0.1574 |
| H₂CO B2PLYP fc | def2-SVP | 6.4e-7 | 1.3e-8 | 3.5e-6 | 1.5e-5 | 1.5e-5 | 0.2127 |
| NH₂ B2PLYP fc | def2-SVP | 1.8e-7 | 4.6e-11 | 4.9e-7 | 1.3e-5 | 1.3e-5 | 0.0574 |
| H₂O PBE0-DH fc | def2-SVP | 9.8e-8 | 8.1e-10 | 8.8e-8 | 8.2e-7 | 8.1e-7 | 0.0319 |
| NH₂ PBE0-DH fc | def2-SVP | 2.9e-8 | 3.7e-10 | 5.5e-7 | 2.0e-5 | 2.0e-5 | 0.0268 |

The double-hybrid inputs set `Z_GridXC 6` and `Z_IntAccXC 5.0`. With the small
default grid of the ORCA response equations, the B2PLYP tensors of the three
molecules differ from ours by 2.3e-4 to 4.0e-4, mainly in the SCF part.
Relaxed dipoles of ORCA in twelve fields for H₂O/B2PLYP identify the
cause. They differ by 3.6e-4 from its own analytic tensor and by 4.7e-5 from ours.

ORCA 7.0.0 needs the LibXC form of B2PLYP for this property. It stopped for
PR2SCAN50 because third derivatives were unavailable, and for ωB2PLYP in
the response module. These two cases were therefore checked only by our finite
fields, for PR2SCAN50 itself and for RSX-QIDH as the range-separated example.

## Cost

The amplitudes are stored once per spin pair, $o^2v^2$ numbers. First-order
amplitudes are formed in batches. Four sets of three-index integrals of size
$o\,n\,n_\mathrm{aux}$ are kept in memory. Work scales as MP2, $o^2v^2n_\mathrm{aux}$,
for the unperturbed and each of the three perturbed amplitude sets. There is no
out-of-core path.

Benzene, def2-TZVP (222 basis functions), density-fitted SCF, frozen core.
Times are for the complete property call after the SCF, on the GPU for a second call.
The two devices agree within 5e-7 a.u.

| Method | 8 CPU cores | A100 |
|---|---:|---:|
| RI-MP2 | 36 s | 2.1 s |
| B2PLYP | 113 s | 4.3 s |

## Reproduction

```sh
python -m pytest -q tests/test_mp2_polar.py
python -m benchmarks.mp2_polar
python -m benchmarks.mp2_polar --gpu
```

To regenerate the reference, save each stored `input` as
`<root>/<case>/calc.inp`, run ORCA with the output in `calc.out` and use
`python -m benchmarks.mp2_polar --extract <root>`.

## Not tested

Linear dependencies in the orbital basis, elements beyond the second row,
systems larger than benzene and small-gap references. Vibrational contributions
are outside the scope.

## Sources

- Z-vector method: N. C. Handy, H. F. Schaefer, J. Chem. Phys. 81, 5031 (1984), [10.1063/1.447489](https://doi.org/10.1063/1.447489).
- Double-hybrid second derivatives with RI-MP2: G. L. Stoychev, A. A. Auer, F. Neese, J. Chem. Theory Comput. 14, 4756 (2018), [10.1021/acs.jctc.8b00624](https://doi.org/10.1021/acs.jctc.8b00624).
- MP2 polarizabilities with local orbitals: G. L. Stoychev, A. A. Auer, J. Gauss, F. Neese, J. Chem. Phys. 154, 164110 (2021), [10.1063/5.0047125](https://doi.org/10.1063/5.0047125).
- B2PLYP: S. Grimme, J. Chem. Phys. 124, 034108 (2006), [10.1063/1.2148954](https://doi.org/10.1063/1.2148954).
- SCS-MP2: S. Grimme, J. Chem. Phys. 118, 9095 (2003), [10.1063/1.1569242](https://doi.org/10.1063/1.1569242).

The working equations above were derived directly from the Lagrangian and were
not compared term by term with the cited papers.

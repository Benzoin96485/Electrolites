# Orbital response and analytic nuclear gradients of FIC functionals

The [stationary integral derivatives](M5_FIC_MRCI_RESPONSE.md) support
three orbital choices. All include the CASCI vector, the contracting
states and their metric projector. They differentiate the total
functional of MRCI, DDCI3, CEPA(0), ACPF or AQCC as returned in `e_tot`.
To include the optional MRCI Davidson energy, set
[davidson=True](M5_FIC_MRCI_DAVIDSON.md) in the property call.

- `r.properties('rhf', mc=mc)` follows a CASCI on canonical closed-shell
  RHF subspaces. Supply the fitted or exact CASCI object used in the
  energy calculation. The active set can include both occupied and
  empty RHF orbitals.
- `r.properties('casscf', mc=mc)` follows a converged, unconstrained
  single-state CASSCF. For a partially frozen core, use the Fock
  matrix of the selected CAS state to separate the frozen and correlated
  inactive orbitals before solving the FIC energy.
- `r.properties('sa-casscf', mc=mc)` follows [shared CASSCF
  orbitals](M5_FIC_MRCI_STATE_AVERAGE.md) optimized with fixed
  state weights. Its partial frozen-core split follows the averaged
  Fock projector.

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_mrci import fic_ddci3

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend')
mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-12, max_cycle=120, diis_space=12)
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False
mc.kernel()
assert mf.converged and mc.converged
r = fic_ddci3(mc, nfrozen=1, density_fit=mc.with_df, conv_tol=1.e-10)
p = r.properties('rhf', mc=mc)
print(p.dipole(), p.orbital_gap)
print(p.nuclear_gradient())
parts = p.nuclear_gradient(components=True)
fit = p.fitting_gradient_components()
```

Use exact integrals by omitting both the fit in the RHF construction
and `density_fit=` in the FIC call. The component dictionary `parts`
contains `one_body`, `two_body`, `pulay`, `nuclear` and `total`, all
in Eh/bohr with shape `(natm, 3)`. For fitted runs the additional `fit`
dictionary resolves `two_body` into `primary`, `auxiliary` and `metric`.
The signs correspond to the gradient, so the force is its negative.

## Derivative

The fixed-orbital [CASCI derivative](M5_FIC_MRCI_RESPONSE.md#stationarity-and-moving-contraction)
provides $D$ and $\Gamma$. The reference and correlation increment
are kept separate for RHF and single-state CASSCF when forming orbital gradients from
$D:\delta h + \Gamma:\delta g/2$. The
[shared orbital adjoint](../electrolites/_fic_nevpt_orbitals.py)
then acts on both terms. The RHF calculation eliminates rotations
between same-occupation subspaces and solves the occupied–virtual
CPHF system. For CASSCF, the projected CASCI inverse eliminates the
active CI variables from the orbital Hessian. A partially frozen core
adds the response of the selected-state Fock split, including its
dependence on the CASCI density. The two paths share the
[orbital equations and conventions](M5_FIC_NEVPT_RELAX.md). For
state-averaged CASSCF the [ensemble response](M5_FIC_MRCI_STATE_AVERAGE.md)
uses the complete target derivative as the orbital source.

The final $D$, $\Gamma$ and energy-weighted matrix $W$ include orbital
response. With the AO overlap $S$, the gradient is

$$
dE = D:dh + \tfrac12\Gamma:dg - W:dS + dE_\mathrm{nuc}.
$$

With [a common fit](M5_FIC_MRCI_RI.md), the ERI term uses
$\partial E/\partial B$ and $\partial E/\partial V$ including
auxiliary rank projection. The primary and auxiliary terms are the
two centre derivatives of $B$. The metric term differentiates $V$.
See [the integral contractions](../electrolites/_fic_nevpt_nuclear.py).

## Conditions

Use the original `mc`, complete real spatial MOs, an isolated CAS root,
a stable metric rank and a nonsingular orbital Hessian. The
`orbital_gap` diagnostic is the smallest absolute Hessian eigenvalue
in Eh. `gap_tol` also bounds the same-occupation selection gaps
and frozen-core separation. Preserve the orbital selection around
the point of differentiation, especially at small gaps. The
[small-system limits](M5_FIC_MRCI_RESPONSE.md#scope) apply. Tighten
the FIC and reference solves for gradients, especially if the
stationarity checks fail.

Nuclear derivatives require the unchanged vacuum, field-free,
all-electron point-nucleus Hamiltonian. In RI-RHF mode the RHF and
CASCI objects must share the fit. `backend='gpu'` uses the device
for the FIC contractions, determinant actions, fit derivatives and
AO gradient contractions. Orbital and CASCI response systems and
integral preparation run on the host.

## Independent reoptimization

The [benchmark](../benchmarks/fic_mrci_orbitals.py) rebuilds the
integrals and reoptimizes the appropriate reference at every displaced
point on the CPU. The spin and overlap of the selected state and
the external metric ranks are checked. The ensuing FIC calculation
uses the [dense all-electron determinant comparison](M5_FIC_MRCI_RI.md#independent-determinant-comparison)
for all five methods. No production energy or derivative is called
at a displaced point.

Run `python -m benchmarks.fic_mrci_orbitals` with and without `--fit`.
Use `--cartesian` on `--case beh2` and `--case nh2` to add all nine
coordinates. Use `--case beh2-casscf --partial` to freeze one of
the two inactive orbitals. The partial case deliberately retains
the selected-state Fock split even when the frozen-core diagnostic
warns of mixing. The regular BeH₂ CASSCF case correlates both core
orbitals. The other cases are BeH₂ and excited singlet H₂O on RHF
orbitals and doublet NH₂ on CASSCF orbitals, each with one frozen
orbital. Inputs use STO-3G, optionally with Weigend fitting.

For each direction, two central differences with step ratio two give
a Richardson estimate. Coarser steps are 0.002 bohr for the geometry
and 0.0002 bohr for individual fit contributions. The fit probes
move one set of centres in the three-centre integrals alone, or move
the auxiliary centres in the metric alone. Fields on $h$, $g$, $B$
and $V$ use the [static comparison steps](M5_FIC_MRCI_RESPONSE.md#independent-field-checks)
with one adjustment for the RHF two-body field below.

The CPU comparison used `conv_tol=1.e-10` and the default external
cutoff. The table gives maximum absolute errors for 455 slopes from
1820 displaced energies. Geometry errors are in Eh/bohr.

| Variation | Per integral model | Exact | Fitted |
|---|---:|---:|---:|
| One-body field | 25 | 3.06e−10 | 4.07e−10 |
| Two-body field | 25 | 7.70e−10 | 1.13e−9 |
| Three-centre field | 25 | — | 2.78e−9 |
| Coulomb metric field | 25 | — | 2.07e−9 |
| Nuclear geometry | 115 | 1.08e−10 | 1.16e−10 |
| Primary centres only | 25 | — | 1.37e−10 |
| Auxiliary centres only | 25 | — | 3.09e−10 |
| Metric centres only | 25 | — | 6.21e−10 |

### RHF step sensitivity

In BeH₂ the canonical RHF gap between the selected active virtual
orbital and the first external orbital is only 0.000843 Eh for exact
integrals and 0.000848 Eh with fitting. For DDCI3 the two-body field
can move this subspace appreciably. A step scan gives the following
absolute slope errors after extrapolation with the same analytic
derivative at every step.

| Coarser step | Exact integrals | Fitted integrals |
|---:|---:|---:|
| 2.e−4 | 2.26e−7 | 2.22e−7 |
| 1.e−4 | 1.43e−8 | 1.39e−8 |
| 5.e−5 | 7.70e−10 | 1.13e−9 |
| 2.5e−5 | 2.62e−10 | 1.65e−10 |

The near-fourth-order decrease distinguishes truncation of the field
difference from an error in the analytic contraction. Use `--two-step`
to vary the coarser step. The default is 5.e−5 on RHF orbitals
and 1.e−4 on CASSCF orbitals. The largest tabulated step intentionally
exceeds the benchmark tolerance.

The [tests](../tests/test_fic_mrci_orbitals.py) additionally check
force and torque balance, integral scaling, primary plus auxiliary
plus metric closure, a 70-of-71 Coulomb fit, and the full-CAS H₂
limit against conventional and fitted PySCF CASSCF gradients.

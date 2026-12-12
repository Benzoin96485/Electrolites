# M2 correlation track, item 2: open-shell double hybrids

This is the second item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md). It covers the
open-shell part of row A05 and builds on item 1
([M2_DFUMP2_GRAD.md](M2_DFUMP2_GRAD.md)). Double hybrids now run on open
shells with analytic gradients and relaxed densities. The DF-UMP2 gradient
accepts a **UKS** reference, and `DoubleHybrid` uses UKS plus DF-UMP2 when
`mol.spin != 0`. Neither PySCF nor GPU4PySCF has double-hybrid gradients,
closed- or open-shell.

```python
from electrolites.dhdft import DoubleHybrid

dh = DoubleHybrid(mol, 'B2PLYP', frozen=ncore)   # mol.spin != 0 -> UKS
dh.kernel()                                       # E_KS + c_os E_os + c_ss E_ss
g = dh.Gradients().kernel()
dm = dh.mp.make_rdm1_relaxed(ao_repr=True)       # (2, nao, nao)
```

`DoubleHybrid(..., unrestricted=True)` forces UKS on a closed shell too.
Any GPU4PySCF `DFUMP2` on a UKS gets the same gradient through
`mp.Gradients()`, with `mp.ps`, `mp.pt` as the PT2 coefficients.

## What the gradient adds on a UKS reference

The UHF path of item 1 carries over. These terms change:

- **Response.** G_σ is `mf.gen_response(hermi=1)`: J of the total density,
  minus hyb·K of spin σ, plus the UKS XC kernel
  Σ_τ f_xc^{στ} ρ_τ. It is used in the Z-vector, the Lagrangian and the
  energy-weighted density. On density-fitted SCFs the response densities
  go in as exact factors (item 1's fix). The factorized and dense UKS
  responses agree to 1.5e-14.
- **J/K cross terms.** The K part is scaled by the functional's hybrid
  fraction.
- **XC cross term.** `xc_cross_grad_u` gives
  d/dX Σ_σ P_rel^σ · V_xc^σ[D_α, D_β] at fixed densities. Its two parts
  are the basis-function derivative of each V_xc^σ contracted with
  P_rel^σ, and that of ρ_D^τ under w_τ = Σ_σ f_xc^{στ} ρ_P^σ contracted
  with D^τ. In the closed-shell limit (f^αα + f^αβ = 2 f) it equals the
  restricted `xc_cross_grad` to 4e-17.

The energy convention is the closed-shell one: E = E_KS + c_os E_os +
c_ss E_ss, with DF-UMP2 on the KS orbitals and eigenvalues and no singles
term. As in the RKS double hybrids and GPU4PySCF's default KS gradient,
there is no grid response. The gradient refuses some functionals before
the amplitudes are formed:

- meta-GGA and NLC parents raise;
- range-separated parents raise.

## Validation

Run with `python tests/test_dhdft_uks.py` (15 checks) on an A100-80GB.
`quick` keeps the first two cases of sections 3 and 4. Every SCF that
feeds a finite difference is converged on the host (PySCF UKS, max |g| <
1e-11) and moved to the device. The double-hybrid energy is not
variational in the orbitals, so a looser SCF shows up directly as FD
noise. The grid is (75, 302).

**1. Closed-shell limit.** A UKS double hybrid built from the RKS orbitals
of distorted water (cc-pVDZ) is compared with the RKS double hybrid.

| functional | SCF | frozen | ΔG (Eh/Bohr) | ΔP_rel |
|---|---|---|---|---|
| B2PLYP | DF | 1 | 1.9e-12 | 2.8e-17 |
| PBE0-DH | exact | 0 | 9.7e-12 | 1.3e-11 |

**2. Energy against the CPU recipe.** The recipe is PySCF UKS with the
same DFT part, grid and fitting basis, plus PySCF `dfump2_native` scaled by
(c_os, c_ss).

| system | functional | E (Eh) | ΔE |
|---|---|---|---|
| NH2 (²B1), cc-pVDZ | B2PLYP | −55.8162829234 | 1.6e-13 |
| CH2 (³B1), def2-SVP | PBE0-DH | −39.0606866850 | 1.6e-12 |

**3. Relaxed density against finite fields.** The check is
tr((P^α + P^β) r) against dE/dF, using a Richardson tableau of central
differences at 2e-3 and 1e-3 a.u. A uniform field does not move the grid,
so this checks the Z-vector with the XC kernel and the whole relaxed
density. Three numbers come from the same energies:

- **correlation:** the relaxation of the dipole against the FD of E_corr;
- **total;**
- **KS floor:** tr(D r) against the FD of E_KS, which is exact for the
  variational KS energy.

| system | functional | SCF | frozen | correlation | total | KS floor | relaxation |
|---|---|---|---|---|---|---|---|
| NH2, cc-pVDZ | B2PLYP | DF | 0 | 1.8e-11 | 9.0e-11 | 7.5e-11 | 1.2e-2 |
| CH2 (³B1), def2-SVP | PBE0-DH | exact | 1 | 1.5e-11 | 7.2e-11 | 6.4e-11 | 1.8e-3 |
| NH2, cc-pVDZ | LDA DH | DF | 0 | 1.6e-11 | 1.2e-10 | 1.1e-10 | 1.1e-2 |
| FeCl4⁻ (S = 5/2), def2-SVP | B2PLYP | DF | 25 | 1.7e-10 | 1.6e-8 | 1.6e-8 | 2.0e-2 |

The "relaxation" column is the largest dipole component of the
correlation-relaxed density, |tr(P_rel r)|, in a.u. The FeCl4⁻ anion needs
a three-level tableau (4e-3, 2e-3 and 1e-3 a.u.). A step-size scan along x
shows why: the plain central difference converges exactly as h², by
3.95–4.01× per halving, in both the correlation and KS parts. After one
Richardson level at 4e-3/2e-3, the anion's large higher-order
hyperpolarizabilities still leave 3e-8 of O(h⁴) error. A constant error in
the analytic density would have broken the h² scaling at the smallest
steps. It did not, to about 2e-9. The FeCl4⁻ coordinates sit about 20 Å
from the origin, so tr(D r) is about 1000 a.u. and the KS floor of the
total is round-off in E_KS amplified by the tableau.

**4. Gradient against frozen-grid finite differences.** The FD is central,
Richardson over 4e-3 and 2e-3 Bohr. Every displaced SCF uses the reference
geometry's grid points and weights. A gradient without grid response is
exactly the derivative of that energy, so the comparison is tight. With the
usual moving grid, it would be off by the missing grid response; the RKS
test uses a 2e-6 gate for that reason. The three numbers are as in item 1:
the correlation part (g − g_KS against the FD of E_corr), the total, and
GPU4PySCF's own KS gradient against the FD of E_KS.

| system | functional | SCF | frozen | components | correlation | total | KS floor |
|---|---|---|---|---|---|---|---|
| NH2, cc-pVDZ | B2PLYP | DF | 0 | all 9 | 2.8e-13 | 4.9e-11 | 4.9e-11 |
| CH2 (³B1), def2-SVP | PBE0-DH | exact | 1 | all 9 | 8.8e-12 | 3.2e-11 | 2.5e-11 |
| NH2, cc-pVDZ | LDA DH (0.5 HF + 0.5 Slater, 0.75 VWN5; 0.25/0.2) | DF | 0 | all 9 | 5.7e-13 | 9.1e-11 | 9.2e-11 |
| FeCl4⁻ (S = 5/2), def2-SVP | B2PLYP | DF | 25 | 8 | 1.7e-10 | 1.4e-8 | 1.4e-8 |

- **FeCl4⁻ floor.** The 1.4e-8 floor is GPU4PySCF's own UKS gradient
  against the FD of the same energies. It is outside the correlation code,
  and larger than the UHF floor of item 1 (5.7e-9). Its source is not
  established here. With the SCF converged only to |g| < 1e-10, the
  correlation part was 1.0e-9 instead of 1.7e-10.
- **Pass rule.** As in item 1: the correlation part below 2e-9, and the
  total below max(2e-9, 1.5 × floor).

**5. Bindings and refusals.**

- An open-shell `DoubleHybrid` builds a UKS and a `DFUMP2`, and its
  `Gradients()` equals `dh.mp.Gradients()` to 4e-15.
- A meta-GGA (TPSS) parent and a range-separated (CAM-B3LYP) parent raise.

`tests/test_dhdft.py` (RKS), `tests/test_dfump2_grad.py quick` (UHF) and
`tests/test_dfmp2_grad.py` still pass.

## Performance

Measured with `benchmarks/dfmp2_grad_bench.py --dh B2PLYP` on the Cu
macrocycle²⁺ (S = 3/2, 60 atoms, def2-SVP, 515 AO, 1683 RI functions,
26 frozen). The run uses one A100-SXM4-80GB, the default grid, and gives
⟨S²⟩ = 3.77.

| step | time |
|---|---|
| UKS-B2PLYP SCF (DF) | 55.8 s |
| UKS gradient | 1.4 s |
| DF-UMP2 energy | 1.8 s |
| **double-hybrid gradient** | **21.1 s** |

Breakdown of the 21.1 s:

| stage | time |
|---|---|
| amplitudes | 2.3 s |
| Y, Z | 0.9 s |
| Z-vector (40 iterations at 1e-7, each with the XC kernel) | 7.7 s |
| Lagrangian | 0.9 s |
| SCF gradient and h1/S terms | 1.6 s |
| J/K cross terms | 5.0 s |
| XC cross term | 1.1 s |
| three-index derivatives | 1.7 s |

The memory pool holds 1.0 GB after the gradient. The UHF-MP2 gradient on
the same molecule takes 14.9 s. The difference is mostly the XC kernel in
each Z-vector iteration (7.7 s against 3.2 s).

With exact SCF integrals, the Z-vector calls one GPU4PySCF direct J/K build
per iteration. On CH2/def2-SVP that build costs 0.38 s, against 0.003 s
for the density-fitted one. So the exact-JK CH2 gradient takes 9.7 s
(26 s on the first call, with kernel compilation), against 1.3 s with DF.
This is the same for UHF references, so prefer DF SCFs.

## Limits and next steps

- **High-spin ROHF-MP2 gradients.** The second half of D01, done in
  item 3 ([M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md)).
- **Meta-GGA and range-separated parents** (PWPB95, DSD-PBEB95, ωB2PLYP,
  RSX-QIDH) need the meta-GGA XC cross term and kernel, and the RSH K
  response and cross term. These are row A05's remaining parents.
- **Grid response** is missing for double-hybrid gradients, closed- and
  open-shell, as for GPU4PySCF's default KS gradient.
- **Dispersion corrections** (for example B2PLYP-D3) are not added by
  `DoubleHybrid`.

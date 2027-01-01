# Paramagnetic NMR shieldings

`electrolites.pnmr` calculates the shielding tensor of a molecule with unpaired
electrons at a temperature, with zero-field splitting (roadmap I05). The tensors
come from a UHF or UKS reference, from the user, or from the spin-orbit states of a
CAS calculation. The orbital shielding is described in [M3_NMR.md](M3_NMR.md).

```python
from pyscf import dft, gto
from electrolites import pnmr

mol = gto.M(atom="C 0 0 0; H 0 .99 .42; H .2 -.96 .45", basis="def2-tzvp", spin=2)
mf = dft.UKS(mol, xc="pbe0").run(conv_tol=1e-11, conv_tol_grad=1e-7)

r = pnmr.shielding(mf, temperature=[200., 298.15])
r.isotropic                     # [T, nucleus] in ppm
r.total, r.orbital, r.spin      # tensors sigma[B, m]
r.contact, r.pseudocontact      # two parts of r.spin
r.terms["shift", "fc"]          # g shift times Fermi contact
r.g, r.D_cm, r.A_MHz, r.g_N     # the tensors used

# tensors from elsewhere: A[nucleus, electron, nucleus axis] in MHz, D in cm^-1
pnmr.from_tensors(A, g_N, 298.15, 1.5, g=g, d=D, orbital=sigma_orbital)
# or replace some of the calculated ones
pnmr.shielding(mf, g=g_cas, d=D_cas)
```

## Equations

The spin Hamiltonian of an isolated multiplet is

$$H = \mathbf S D\mathbf S + \mu_B\mathbf B g\mathbf S + \mathbf S A\mathbf I .$$

The shielding is the mixed second derivative of the free energy with respect to the
field and the nuclear moment. With the levels $E_a$ of $\mathbf S D\mathbf S$, the
partition function $Q$ and $\beta = 1/kT$,

$$\sigma = \sigma^{\rm orb} - \frac{\mu_B S(S+1)}{3kT g_N\mu_N}\, g Z A ,$$

$$Z_{ij} = \frac{3}{S(S+1)}\frac{1}{Q}\sum_{ab} \langle a|S_i|b\rangle\langle b|S_j|a\rangle
\frac{e^{-\beta E_a}-e^{-\beta E_b}}{\beta(E_b-E_a)} .$$

The last factor is $e^{-\beta E_a}$ for $E_a = E_b$. It is evaluated without a
threshold, so nearly degenerate levels need no special care. Without splitting, and
for $S = 1/2$, $Z$ is the unit matrix. For $kT \gg D$

$$Z = 1 - \frac{(2S-1)(2S+3)}{10\,kT} D + O(T^{-2}) .$$

**Contact and pseudocontact parts.** `contact` contains the isotropic part of $A$ and
`pseudocontact` its anisotropic part. The isotropic average of the second part vanishes
when $g$ and $Z$ are isotropic. `terms` divides the same sum by the parts of $g$
(`free`, `shift`) and of $A$ (`fc`, `sd`, `soc`, `gauge`). The `soc` part of $A$ has an isotropic
contribution, which counts as contact in the trace split. For the decomposition
into Fermi contact and spin-dipolar fields in [Pell et al., Eqs. (4.209)–(4.213)](https://www.repository.cam.ac.uk/items/cfdbdf45-2449-4415-870c-cbb57e03783a),
sum `terms` over the parts of $g$ for `fc` and `sd` separately. Keep `soc` and
`gauge` distinct when present.

**Far nuclei.** `susceptibility` returns $\chi = \mu_0\mu_B^2 S(S+1)\,gZg^T/3kT$ in m³ per
molecule. `point_dipole(chi, vectors)` returns the shielding at a distance
$\mathbf r$ (in bohr) from a point with this susceptibility,

$$\sigma = -\frac{1}{4\pi r^3}\,\chi\left(\frac{3\mathbf r\mathbf r^T}{r^2} - 1\right) .$$

**Wave functions.** `state_shielding(energies, moment, hyperfine, g_N, T)` uses the same
expression for any set of states with $H = \mu_B\mathbf B\cdot\mathbf M +
\sum_m h_m I_m$. `cas_shielding(interaction, atoms, T)` fills it with all spin-orbit states of a
`qdpt.Interaction`, for example from [`cas_magnetic`](M5_CAS_MAGNETIC.md), with
$\mathbf M = \mathbf L + g_e\mathbf S$. It needs no spin Hamiltonian and includes excited
multiplets. It also contains the orbital term between the CAS roots. Adding a
complete orbital shielding from another calculation would count this term twice.
`cas_hyperfine(interaction, atom, nuclear_g)` returns the individual electronic
operators in MHz for [nuclear relaxation](M3_PNMR_RELAXATION.md).

## Calculated tensors

| Tensor | Function | Options of `pnmr.shielding` |
|---|---|---|
| orbital shielding | `nmr.shielding`, London orbitals | |
| $g$ | `epr_response.g_tensor` | `origin`, `soc` |
| $A$ | `efg_hfc.hfc`, `epr_response.hyperfine_soc`, `hyperfine_gauge` | `soc`, `gauge`, `g_factors` |
| $D$ for $S \ge 1$ | `epr_response.zfs` | `zfs_options` |

The index order is $g$[field, electron] and $A$[electron, nucleus], as in ORCA. The hyperfine
matrices of `kramers.kramers_tensors` have the nuclear index first, so use the transpose. All
tensors must refer to the same axes and the same electron spin. $A$ and $g_N$ must
belong to one isotope. The shielding itself does not depend on the isotope.

## Validation

`tests/test_pnmr.py`, about 10 s:

| Check | Result |
|---|---|
| Second derivative of the free energy of the spin Hamiltonian at finite field, S = 1/2 to 5/2, 1.5 to 300 K, non-symmetric $g$ and $A$, extrapolated from two steps | 2e-5 relative (test limit) |
| Doublet and isotropic doublet | closed formula |
| High temperature, S = 1 to 7/2 | the error of the expansion falls as $T^{-2}$ |
| Low temperature, S = 1, D > 0 | $3kT/D$ for the field in the plane, zero along the axis |
| Near degeneracy, rotation, sums of the parts, isotope | pass |
| Distant point spin with a hyperfine tensor against `point_dipole` | 1e-8 relative |
| Curie constant of a spin 1/2 | 0.375 cm³ K/mol |
| `cas_shielding` of OH at low temperature | the ground doublet with $g$ and $A$ of `kramers_tensors` gives the 1/T term |

One UKS case was run on CPU and GPU. The totals agree within 0.024 ppm for values up to
7e4 ppm.

### ORCA 7.0.0

`benchmarks/pnmr.py` compares with `orca_pnmr`
([data](../benchmarks/data/pnmr_orca7.json)). With the tensors of ORCA as input:

| Case | Largest deviation of $Z$ | Largest deviation of the shielding after a common factor |
|---|---|---|
| Model, S = 3/2, 20 to 300 K | 5e-7 | 0.5 ppm of 1.6e6 |
| Model, S = 5/2, 2 to 10 K | 7e-7 | 5.2 ppm of 2.5e7 |
| CH₂, S = 1, 298 K | 5e-7 | 5e-4 ppm of 8e4 |
| NH₂, S = 1/2, 298 K | 0 | 5.1e-4 ppm of 4e4 |

For each case the benchmark reports the least-squares ratio of the calculated spin
tensor to the ORCA tensor. It is about 1 − (1.2 to 1.3)×10⁻⁶. The column above
gives the residual after dividing by this factor. No scaling is applied in the
library. A common prefactor or rounding of the inputs could contribute. The
comparison does not identify an individual physical constant.

With tensors calculated here, PBE0/def2-TZVP at 298 K, isotropic values in ppm:

| Nucleus | Orbital | Contact | Pseudocontact | Spin | ORCA spin |
|---|---:|---:|---:|---:|---:|
| CH₂, H1 | 30.422 | 1172.529 | 1.613 | 1174.141 | 1174.164 |
| CH₂, C | 126.490 | −67746.525 | −16.470 | −67762.995 | −67764.597 |
| NH₂, H1 | 15.832 | 1670.790 | −0.362 | 1670.428 | 1670.458 |
| NH₂, N | −230.577 | −7570.021 | 16.039 | −7553.982 | −7555.674 |

All elements of the orbital tensors agree within 0.0034 ppm. The spin part differs because
the tensors differ slightly: the contact density depends on the radial grid,
and the two-electron gauge term of $g$ and the default prefactors of $D$ are not the same
(see [M3_EPR_RESPONSE.md](M3_EPR_RESPONSE.md)). The comparison uses `spin_spin='direct'` and
`formula='pederson-khanna'`, which are the defaults of ORCA.

## Limits

- One isolated multiplet in the linear regime of the field. For thermally populated
  excited states use `cas_shielding` or `state_shielding`.
- $D$ is the only zero-field term of the spin Hamiltonian. Higher-order terms for
  $S \ge 3/2$ and exchange-coupled centers can enter through `state_shielding`.
- The SCF tensors are linear in the spin-orbit coupling. This is not sufficient for ions
  with nearly degenerate ground states. Spin contamination is not projected out.
- `cas_shielding` has no diamagnetic term, no diamagnetic gauge correction and a common gauge
  origin. Only active orbitals contribute, so spin polarization of the core is missing.
- No picture change of the hyperfine operators. Nothing was compared with experiment.

## Sources

- Van den Heuvel, Soncini, J. Chem. Phys. 138, 054113 (2013),
  [10.1063/1.4789398](https://doi.org/10.1063/1.4789398), and Soncini, Van den Heuvel, J. Chem. Phys. 138,
  021103 (2013), [10.1063/1.4775809](https://doi.org/10.1063/1.4775809): the expression with $Z$.
- Kurland, McGarvey, J. Magn. Reson. 2, 286 (1970),
  [10.1016/0022-2364(70)90100-9](https://doi.org/10.1016/0022-2364(70)90100-9).
- Review: Pell, Pintacuda, Grey, Prog. Nucl. Magn. Reson. Spectrosc. 111, 1 (2019),
  [10.1016/j.pnmrs.2018.05.001](https://doi.org/10.1016/j.pnmrs.2018.05.001).
- ORCA 7.0 manual, sections 5.22.9, 5.22.10 and 9.2.14.

The [free-energy derivation, Eqs. (8)–(10) and (14)](https://arxiv.org/pdf/1211.5891)
gives the thermal weighting above, including the degenerate limit. The
[spin-multiplet result, Eqs. (3)–(4)](https://arxiv.org/pdf/1212.3830) includes
matrix elements between different zero-field levels. `thermal_response` uses
the exponential divided difference for any nonzero energy separation. The
finite-field test checks this independently of `orca_pnmr`.

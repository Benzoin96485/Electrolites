# Hyperfine couplings from open-shell DLPNO-CCSD

Item F05 of the [development plan](Electrolites_Next_Development_Plan.md).
[dlpno_hfc](../electrolites/dlpno_hfc.py) computes alpha and beta densities of high-spin
DLPNO-CCSD. From them it takes the Fermi contact and spin-dipolar hyperfine tensors, the electric
field gradients (EFG) and the spin populations. The thresholds of ORCA's `DLPNO-HFC1` and
`DLPNO-HFC2` are available as presets.

## Usage

```python
from pyscf import gto, scf
from electrolites import dlpno_hfc

mol = gto.M(atom='N 0 0 0; H 0 .8 .6; H 0 -.8 .6', spin=1,
            basis={'N': 'cc-pcvdz', 'H': 'cc-pvdz'})
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)

r = dlpno_hfc.kernel(mf, 'dlpno-hfc2', density=('unrelaxed', 'relaxed'))
r.e_tot
r.hfc['unrelaxed'][0]['A_iso']       # MHz, atom 0. Also A_dip, A, rho_spin
r.efg['relaxed'][0]['V']             # a.u., also C_Q_MHz and eta
r.populations['relaxed']['mulliken'] # spin per atom, also 'lowdin'
r.dm['unrelaxed']                    # alpha and beta AO densities
```

A UHF is correlated through its quasi-restricted orbitals (QRO), an ROHF directly. The entries of
`hfc` and `efg` are those of [efg_hfc](M1_EFG_HFC_BS.md), with the same units and isotopes. The
key `'scf'` holds the values of the mean field. Any threshold can be given as a keyword.

* The core is correlated by default. `frozen_core=True` freezes it.
* `auxbasis` is the correlation fitting set. Choose one that covers core correlation.
* `driver='gpu', backend='cupy'` uses the GPU energy driver and the GPU transpose solves.
* `densities(solver, 'relaxed')` takes an existing `DLPNO_CCSD_T` or `CPUUDLPNO` object. It also
  accepts `level='mp2'`.

## Densities

Let $E[h^\alpha,h^\beta]$ be the DLPNO energy with a one-electron Hamiltonian that depends on the
spin. The density is

$$D^\sigma_{\mu\nu}=\frac{\partial E}{\partial h^\sigma_{\mu\nu}},\qquad
\rho^s=D^\alpha-D^\beta.$$

The field enters the correlation energy only through the Fock matrices $F^\sigma$. One reverse
sweep of the [open-shell adjoint](DLPNO_OPEN_GRADIENT.md) gives the derivative. It solves the
transposed CCSD equations, i.e. the $\Lambda$ equations, and those of the local MP2.

| `density` | Fixed quantities |
|---|---|
| `'unrelaxed'` | reference orbitals, localized orbitals, pair natural orbitals (PNOs) |
| `'relaxed'` | PNO coefficients in the projected atomic orbitals. They are orthonormalized symmetrically in the current metric. The SCF, QRO, frozen-core and localization conditions respond. |
| `'derivative'` | none. The PNOs respond as well. |

Without truncation `'unrelaxed'` is the usual
$\langle 0|(1+\Lambda)e^{-T}p^\dagger q\,e^{T}|0\rangle$, and `'relaxed'` and `'derivative'` agree.
All three include the MP2 corrections of the energy for weak pairs and discarded PNOs.

`'derivative'` is the exact derivative of the truncated energy. The PNO response divides by
differences of occupation numbers across the cut. It therefore converges less smoothly than the
other two (see below). ORCA provides the unrelaxed density for open-shell DLPNO-CCSD.

## Presets

ORCA 7.0 prints these thresholds for the two keywords. The manual gives no numbers and refers to
Saitow and Neese, where the settings are called Default1 and Default2.

| ORCA | `DLPNO-HFC1` | `DLPNO-HFC2` | Option here |
|---|---|---|---|
| `TCutPNO` | 1e-7 | 1e-8 | `T_CUT_PNO` |
| `TCutPNOSingles` | 0 | 0 | `T_CUT_PNO_DIAG_SCALE=0` |
| `TCutPairs` | 1e-4 | 1e-4 | `T_CUT_PAIRS` |
| `TCutPre` | 1e-6 | 1e-6 | `T_CUT_PRE` |
| `TCutDO` | 5e-3 | 5e-3 | `T_CUT_DO` |
| `TCutMKN` | 1e-4 | 1e-4 | `T_CUT_MKN` |
| `TCutPAO` | 1e-4 | 1e-4 | `T_CUT_CPAO` |
| `TScaleTCutPNO_SD` | 0.1 | 0.1 | `T_CUT_PNO_SD_SCALE` |
| `TScalePNO_Core` | 1e-3 | 1e-3 | `T_CUT_PNO_OPEN_CORE_SCALE` |

* The singles live in the PNOs of the diagonal pairs here. A zero scale keeps their complete
  domain, for the doubles of these pairs too. ORCA has separate singles PNOs.
* `SD` is interpreted as the pairs of a doubly and a singly occupied orbital. ORCA does not explain
  the label.
* `SEPARATE_CORE=True` localizes the correlated core orbitals apart from the valence, as ORCA
  does. The core scale applies to every pair that contains a core orbital.
* PNOs are selected by occupation number only. The first-generation (MP2) PNOs use
  `0.01 T_CUT_PNO`, the ratio of the other presets.
* The amplitudes are converged to 1e-10 Eh and an RMS residual of 1e-9.

**The keywords do not switch on core correlation in ORCA.** Add `!NoFrozenCore`. For NH2 a frozen
core changes $A_{iso}$ of nitrogen from 17.4 to 72.9 MHz (`dlpno-hfc2`).

The three options `T_CUT_PNO_SD_SCALE`, `T_CUT_PNO_OPEN_CORE_SCALE` and `SEPARATE_CORE` are new in
the open-shell drivers. Their defaults (1, 1, False) keep the previous energies.

## Validation

All values use cc-pCVDZ for C, N and O, cc-pVDZ for H, PySCF's `autoaux` fitting set, UHF/QRO
references and correlated core orbitals, unless noted.

**Canonical limit.** With all thresholds off, the code is compared with PySCF UCCSD that uses the
same fitted integrals (NH2, 6-31G). The energy agrees to 3e-12 Eh. The unrelaxed density agrees to
2e-11 (UHF) and 4e-11 (ROHF) in every element. Here `'relaxed'` and `'derivative'` agree to 2e-8.

**Finite fields.** The test adds a spin-dependent field (dipole and nuclear contact operators) to
the one-electron Hamiltonian of NH2. The slope of the truncated energy is compared with the
`'derivative'` density. The error is 8.2e-8 a.u. at a step of 4e-4 and 2.0e-8 at 2e-4. It thus
falls with the square of the step. The extrapolated error is below 1e-7 in all tested cases (UHF
and ROHF, frozen and correlated core, weak pairs present).

**Identities.** The densities contain the right number of alpha and beta electrons to 1e-8. The
spin populations sum to $2S$. The energy, couplings and field gradients do not change when the
molecule is rotated.

**Thresholds.** $A_{iso}$ in MHz, unrelaxed density. A number replaces `T_CUT_PNO`, with all pair
and domain thresholds off.

| Molecule, atom | `dlpno-hfc1` | `dlpno-hfc2` | 1e-9 | 1e-10 | 0 | Canonical CCSD |
| --- | --- | --- | --- | --- | --- | --- |
| NH2, N | 17.148 | 17.384 | 17.421 | 17.420 | 17.428 | 17.428 |
| NH2, H | -67.169 | -67.067 | -67.012 | -67.009 | -67.015 | -67.015 |
| CH3, C | 67.571 | 67.805 | 67.831 | 67.921 | 67.879 | 67.879 |
| CH3, H | -71.234 | -71.106 | -71.088 | -71.117 | -71.120 | -71.120 |
| H2CO+, C | -102.286 | -102.351 | -102.568 | -102.523 | -102.497 | -102.497 |
| H2CO+, O | -33.705 | -34.307 | -35.759 | -36.266 | -36.250 | -36.250 |
| H2CO+, H | 274.834 | 275.360 | 275.874 | 275.894 | 275.894 | 275.894 |
| C2H5, C(1) | 79.696 | 79.984 | 80.311 | 80.318 | 80.328 | 80.328 |
| C2H5, C(2) | -41.928 | -41.938 | -41.929 | -41.951 | -41.918 | -41.918 |
| C2H5, H (C-C-H plane) | 120.993 | 121.021 | 121.200 | 121.201 | 121.204 | 121.204 |

The largest error of `dlpno-hfc2` is 1.9 MHz for the oxygen of H2CO+, and at most 0.34 MHz in the
other molecules.

The three densities (MHz):

| Molecule, atom | Density | `dlpno-hfc1` | `dlpno-hfc2` | 0 |
| --- | --- | --- | --- | --- |
| NH2, N | relaxed | 16.189 | 18.263 | 17.509 |
| NH2, N | derivative | 15.907 | 17.528 | 17.509 |
| NH2, H | relaxed | -67.285 | -67.146 | -67.113 |
| NH2, H | derivative | -67.761 | -66.914 | -67.113 |
| CH3, C | relaxed | 70.916 | 67.656 | 67.988 |
| CH3, C | derivative | 61.523 | 69.780 | 67.988 |
| CH3, H | relaxed | -71.387 | -71.289 | -71.283 |
| CH3, H | derivative | -71.515 | -71.418 | -71.283 |
| H2CO+, C | relaxed | -99.077 | -99.200 | -99.151 |
| H2CO+, C | derivative | -99.230 | -99.217 | -99.151 |
| H2CO+, O | relaxed | -35.346 | -34.762 | -35.951 |
| H2CO+, O | derivative | -32.740 | -34.158 | -35.951 |
| C2H5, C(1) | relaxed | 81.342 | 80.797 | 80.400 |
| C2H5, C(1) | derivative | 79.368 | 79.927 | 80.400 |
| C2H5, C(2) | relaxed | -41.539 | -41.604 | -41.685 |
| C2H5, C(2) | derivative | -41.737 | -41.878 | -41.685 |

Use `'unrelaxed'` as the default. The relaxed contact couplings need tighter PNO thresholds. For
CH3 and `dlpno-hfc1` the relaxed value of carbon is still 3 MHz away from its limit, and the
`'derivative'` value 6 MHz.

**Symmetric molecules.** Planar CH3 has three equivalent hydrogens. Two problems made them
different in earlier tests, and both are solved:

* The Boys localization of the CPU driver could stop at a saddle point, with two C-H bonds mixed.
  `dlpno_hfc.kernel` now requests a verified minimum (`ensure_minimum=True`). `CPUUDLPNO` itself
  keeps its old default.
* The open-shell adjoint lost the density between virtual orbitals of equal energy. The adjoint
  now keeps the orbital frame fixed and carries the off-diagonal Fock elements. No energy gap
  enters. In CH3 (6-31G, exact $D_{3h}$) the untruncated density now agrees with canonical CCSD to
  2e-11. The old error in $A_{iso}$ of hydrogen was about 1 MHz and changed from run to run.
  **The open-shell gradient without triples had the same error.** Its forces on the three
  hydrogens differed by 3e-4 Eh/bohr and now agree to 1e-9.

**GPU.** For CH3 with `dlpno-hfc2` the CPU and GPU energy drivers agree to 1e-10 Eh and 1e-5 MHz for
all three densities (one A100).

## Comparison with ORCA 7.0.0

ORCA used the same geometries, basis sets and fitting sets, `!NoFrozenCore VeryTightSCF`, UHF
references with QROs and the unrelaxed density. The stored values are in
[dlpno_hfc_orca7.json](../benchmarks/data/dlpno_hfc_orca7.json). `python benchmarks/dlpno_hfc.py
--stored` prints them.

**Without truncation the programs agree.** With `TCutPNO`, `TCutPairs`, `TCutPreScr`, `TCutMKN` and
`TCutDO` set to zero, all isotropic couplings of the five geometries agree to 0.003 MHz:

| Molecule | Atoms | ORCA, all cuts 0 | This work, canonical |
|---|---|---|---|
| NH2 | N, H | 17.427, -67.014 | 17.428, -67.015 |
| CH3, planar | C, H | 67.881, -71.121 | 67.879, -71.120 |
| H2CO+ | C, O, H | -102.496, -36.250, 275.893 | -102.497, -36.250, 275.894 |
| C2H5 | C, C, H | 80.328, -41.918, 121.204 | 80.328, -41.918, 121.204 |
| CH3, no symmetry | C, H | 162.154, -55.836 | 162.153, -55.834 |

The spin-dipolar tensors agree to about 1e-4 MHz and the field gradients to 1e-5 a.u. (NH2).

**With the presets they differ.** Largest error of $A_{iso}$ in the molecule against canonical CCSD
in MHz, and error of the energy in 1e-5 Eh:

| Molecule | ORCA `HFC1` | ORCA `HFC2` | ORCA, smallest nonzero `TCutPNO` | Here `hfc1` | Here `hfc2` |
| --- | --- | --- | --- | --- | --- |
| NH2 | 1.50, 30.7 | 1.51, 29.1 | 1.49, 29.1 (1e-12) | 0.28, 5.0 | 0.05, 1.1 |
| CH3 | 0.83, 37.8 | 2.86, 37.0 | 2.89, 36.9 (1e-11) | 0.31, 4.4 | 0.07, 1.6 |
| H2CO+ | 10.51, 24.4 | 9.15, 15.4 | 0.26, 9.5 (1e-11) | 2.54, 15.6 | 1.94, 7.7 |
| C2H5 | 1.41, 9.5 | 0.26, -0.1 | 0.01, 0.1 (1e-11) | 0.63, 5.1 | 0.34, 1.0 |

At the three symmetric geometries ORCA does not approach its own result for `TCutPNO=0` when the
cut is lowered. The energy of NH2 stays 2.9e-4 Eh above it even at 1e-12. The missing energy
already appears in the MP2 guess of the DOMO-SOMO pairs (8.2e-4 Eh, independent of the cut),
although the printed trace of the pair density is complete. In NH2 and CH3
the localized orbitals that ORCA prints have equivalent bonds, so a saddle point of the localization
is not the cause. The effect is absent for CH3 without
symmetry, where a cut of 1e-11 reproduces the full result to 0.005 MHz, and for C2H5.

A likely cause is that PNO directions of some irreducible representations have exactly zero
occupation in ORCA's pair density and are dropped at any nonzero cut. This is an inference from
the numbers. It was not confirmed from the ORCA source or the literature. The preset values of the
two programs should therefore not be expected to agree. No parameter was adjusted to ORCA.

The canonical RI-CCSD of ORCA (`UseQROs`) differs from the present canonical limit by up to
0.025 MHz and 1.1e-4 Eh. The reason was not investigated.

## Limits

* High-spin states, real orbitals, HF references, no ECP, solvent or relativistic Hamiltonian, and
  Boys localization, as for the analytic gradient. No multilevel (fragment) thresholds.
* With triples, the response of virtual orbitals with equal energies is still incomplete. Use
  `triples` with care at symmetric geometries.
* `'unrelaxed'` and `'relaxed'` are not implemented with triples. `'derivative'` accepts
  `triples='t0'` or `'t1'`. The (T) spin density was not tested here beyond the gradient tests.
* First-order terms only. The spin-orbit contribution to the hyperfine tensor is missing.
* The orbital response runs on the CPU, and the adjoint needs much more memory and time than the
  energy. The largest case tested is the ethyl radical in a core-valence double-zeta basis.
* Not tested: several SOMOs, transition metals, large molecules with weak or distant pairs, and
  basis sets made for hyperfine couplings.
* The pair and PNO selection is discontinuous. A finite field that breaks the point group can
  change the rank of a pair density, and finite differences then fail.

## Sources

* M. Saitow, F. Neese, J. Chem. Phys. 149, 034104 (2018),
  [10.1063/1.5027114](https://doi.org/10.1063/1.5027114): open-shell DLPNO-CCSD spin densities and
  the two settings. **The full text was not available for this work.** Section II (the density
  with fixed PNOs, treatment of weak pairs) and the section that defines Default1 and Default2 are
  needed to confirm the preset table and the reading of the SOMO scales.
* M. Saitow, U. Becker, C. Riplinger, E. F. Valeev, F. Neese, J. Chem. Phys. 146, 164105 (2017),
  [10.1063/1.4981521](https://doi.org/10.1063/1.4981521): open-shell DLPNO-CCSD. Not available
  either. The section on the PNOs of DOMO-SOMO pairs would settle the ORCA residual above.
* ORCA 7.0 manual, sections on hyperfine couplings and on DLPNO accuracy settings.

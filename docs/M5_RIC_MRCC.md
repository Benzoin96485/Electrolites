# RIC-MRCCSD

`electrolites.ric_mrcc` computes energies of the renormalized internally contracted
multireference coupled cluster method with singles and doubles for one CASCI or
CASSCF root. It is intended for small molecules and small active spaces.

## Definition

The method is that of Feldmann and Reiher [1] in the spin-free form of Szenes et al. [2],
which ORCA 7 also uses. Orbitals are inactive (C), active (A) and virtual (V). Holes are
H = C ∪ A, particles P = A ∪ V. The cluster operator is normal ordered with respect to the
CAS state (generalized normal order of Mukherjee and Kutzelnigg),

```math
T = \sum_{i\in H,\,a\in P} t^i_a \{a_a^\dagger a_i\}
  + \tfrac14 \sum_{ij\in H,\,ab\in P} t^{ij}_{ab} \{a_a^\dagger a_b^\dagger a_j a_i\},
\qquad t^{x}_{u} = t^{xy}_{uv} = 0 \text{ for all-active indices.}
```

Semi-internal amplitudes such as $`t^{ix}_{uv}`$ and $`t^{xy}_{ua}`$ are included. The
reference coefficients stay fixed. The transformed Hamiltonian is

```math
\bar H = H + [H,T] + \tfrac12[[H,T],T]
 = \bar H_0 + \sum_{pq}\bar H^q_p\{a_p^\dagger a_q\}
 + \tfrac14\sum_{pqrs}\bar H^{rs}_{pq}\{a_p^\dagger a_q^\dagger a_s a_r\} + \dots
```

The energy is $`\bar H_0`$. The residuals are the many-body coefficients
$`\bar H^i_a`$ and $`\bar H^{ij}_{ab}`$, not projections, so no metric is inverted. The linear
commutator is complete. In the double commutator these terms are dropped:

| Part | Dropped |
|---|---|
| Residual | every term in which both amplitudes carry an active index (contracted or free), and every term with a cumulant |
| Energy | terms with the four-body cumulant, and terms in which both amplitudes are doubles with three active indices |

With E the amplitudes without active indices and A the others, the residual keeps
$`\tfrac12[[H,T_E],T_E]+[[H,T_E],T_A]`$ without cumulants. In the energy the second rule
already implies the first. Eight of the twelve legs of $`H_2T_2T_2`$ must be active for the
four-body cumulant. The external legs of the two amplitudes can only contract with $`H`$.
This leaves one external leg per amplitude, so both are doubles with three active indices. The densities needed are those of one, two and
three particles.

The texts say "amplitudes with active indices" and "contractions involving two amplitudes
with active indices". Table 1 of [1] can also be read as a rule for *contracted* active
indices only. The term filter in the authors' archive [3] tests all indices of an amplitude.
We follow it, and the published and ORCA energies below confirm this reading.

In semicanonical orbitals (each diagonal block of the generalized Fock matrix is diagonal)
the amplitudes solve

```math
t_\nu = (\bar H_\nu + t_\nu\Delta_\nu)\,\frac{1-e^{-s\Delta_\nu^2}}{\Delta_\nu},
\qquad \Delta^{ij}_{ab} = \epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b .
```

The flow parameter $`s`$ has the unit $`E_h^{-2}`$. Both papers and ORCA use 0.5 by default.
At $`s=0`$ the energy is the CAS energy.

For spin $`S>0`$ the densities are averaged over $`M_S`$ [2]. They follow from the spin-free
densities of any member of the multiplet.

Consequences of the definition, stated by the authors or direct:

- The energy is size consistent if the reference is.
- It is invariant to rotations within C, A and V, because the orbitals are made semicanonical.
- Without active orbitals it is *not* CCSD but CCSD with the commutator expansion cut after
  second order, and regularized [2].
- It does not converge to FCI for finite $`s`$, and the truncations remain for $`s\to\infty`$.

## Implementation

`_ric_mrcc_diagrams.py` extends the spin-free Wick expansion of the
[MR-EOM module](M5_MR_EOM_SPATIAL.md) by three-body cumulants and by typed amplitudes. It
gives 78 spin-free terms for the linear residual, 212 for the quadratic residual, and 54 and
9871 scalar terms for the energy. The energy is evaluated once after convergence. The
contraction order of each term is optimized with a bound on the intermediates,
$`\max(n^4, n^2 A^4)`$ elements. All integrals over the $`n`$ correlated orbitals are stored
($`n^4`$). A residual costs at most $`O(n^6)`$. N₂/cc-pVTZ with CAS(6,6), 60 orbitals, took
20 to 25 s on 8 to 12 threads and 13 s on one A100.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.ric_mrcc import ric_mrccsd

mol = gto.M(atom='N 0 0 0; N 0 0 1.8', basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 6, 6).run(conv_tol=1e-10, conv_tol_grad=1e-5)
r = ric_mrccsd(mc, s=0.5, nfrozen=2)
if not r.converged:
    raise RuntimeError(f'RIC-MRCCSD residual {r.residual}')
r.e_tot, r.e_corr, r.e_linear, r.e_quadratic
```

`root` selects a CASCI root, `backend='gpu'` contracts with CuPy. The energy is linear in an
orbital error. Converge the CASSCF gradient, not only its energy. Near equilibrium several
CASSCF solutions can exist with different doubly occupied active orbitals, and they give
different correlation energies.

## Validation

```sh
python -m pytest -q tests/test_ric_mrcc.py
python -m benchmarks.ric_mrcc curves flow
```

| Check | Result |
|---|---|
| Residual and energy, linear and quadratic parts, arbitrary amplitudes, against nested commutators of matrices in the full Fock space. Singlet CAS(2,2), doublet CAS(3,3) with and without inactive orbitals, and no active space | below 1e-11 Eh |
| No active space, $`T_1=0`$ (the CCD equations end at second order): PySCF CCSD residuals and energy | below 1e-10 |
| Random rotations within C, A and V. CH₂ singlet and triplet CAS(2,2), triplet CAS(4,4) | below 1e-9 Eh |
| Two distant LiH with different bond lengths, CAS(2,2) × CAS(2,2) | additive to 1e-9 Eh |
| Distant H₂ molecules with inactive orbitals only | additive to 1e-9 Eh |
| Slope at $`s=0`$ from $`t_\nu=s\Delta_\nu H_\nu`$ | 1e-5 relative |
| CPU and GPU, N₂/cc-pVTZ CAS(6,6) | 1.4e-14 Eh |

The matrix check does not use Wick's theorem. Normal-ordered coefficients are traces of
commutators with ladder operators. Terms without cumulants are traces over a Gaussian mixed
state with the same one-particle density.

### ORCA 7.0.0

Same CASSCF orbitals (from ORCA), same frozen core, `D3TPre` and `D4TPre` zero, residual
tolerance 1e-9.

| System | Basis | Frozen | s | $`E_c`$ / Eh | $`E-E_{ORCA}`$ / Eh |
|---|---|---|---|---|---|
| CH₂ triplet CAS(2,2) | 6-31G | 0 | 0.5 | −0.06325452 | 2.6e-10 |
| CH₂ triplet CAS(2,2) | cc-pVDZ | 1 | 0.5 | −0.10793546 | 2.7e-10 |
| NH₂ doublet CAS(3,3) | 6-31G | 0 | 0.5 | −0.08600731 | 1.8e-11 |
| NH₂ doublet CAS(3,3) | 6-31G | 0 | 1.0 | −0.08870906 | −1.0e-10 |
| H₂O, 1.52 Å, CAS(4,4) | 6-31G | 0 | 0.1 | −0.06988456 | −1.7e-10 |
| H₂O, 1.52 Å, CAS(4,4) | 6-31G | 0 | 0.5 | −0.12645001 | −4.0e-10 |
| H₂O, 1.52 Å, CAS(4,4) | 6-31G | 1 | 0.5 | −0.12556277 | −4.1e-10 |
| H₂O, 1.52 Å, CAS(2,1), closed-shell reference | 6-31G | 0 | 0.5 | −0.15234663 | −3.3e-11 |
| N₂, 1.1 Å, CAS(6,6) | 6-31G | 2 | 0.5 | −0.08755261 | −2.3e-10 |
| N₂, 1.8 Å, CAS(6,6) | 6-31G | 2 | 0.5 | −0.08564054 | −1.6e-10 |
| F₂, 1.14 Å, CAS(2,2) | cc-pVDZ | 0 | 0.5 | −0.34407329 | −3.4e-10 |
| F₂, 1.412 Å, CAS(2,2) | cc-pVDZ | 0 | 0.5 | −0.33841545 | −3.6e-10 |

### Published curves

Total energies in the archive [3] of the potential curves of [1], cc-pVDZ, $`s=0.5`$, all
electrons correlated. The archived calculations stopped at an energy change of 1e-6 Eh
without a test of the amplitudes.

| Molecule | Points | Largest deviation / Eh |
|---|---|---|
| F₂, CAS(2,2), 1.14–2.8 Å | 12 | 5.2e-6 at 1.14 Å, 2.8e-6 at 1.2 Å, others below 6e-7 |
| H₂O, CAS(4,4), 0.7–3.0 Å | 19 distances | 3.2e-6 at 2.5 Å, others at most 1.3e-6 |
| N₂, CAS(10,8), 0.8–2.4 Å | 6 | 7.2e-6 at 2.4 Å, others at most 1.2e-6 |

At 1.14 Å for F₂, ORCA with a residual tolerance of 1e-9 gives −199.0089802226 Eh. We get
−199.0089802210 Eh from an independent CASSCF, and the archive has −199.0089749800 Eh. This
deviation is therefore in the archived value. For the other points a loose threshold is the
likely cause but was not verified. The H₂O curve needs the CASSCF solution followed from
3 Å inward. Starting each geometry from RHF orbitals gave another solution below 1.6 Å and
correlated energies up to 0.034 Eh away.

### Flow parameter

Correlation energies in Eh, and DIIS cycles to 1e-8.

| s | H₂O, 1.52 Å, CAS(4,4) | cycles | N₂, 1.8 Å, CAS(6,6), all electrons | cycles |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 0.1 | −0.06988456 | 10 | −0.04637739 | 9 |
| 0.25 | −0.10469269 | 12 | −0.07354925 | 12 |
| 0.5 | −0.12645001 | 14 | −0.08761861 | 14 |
| 1 | −0.14644765 | 18 | −0.09378011 | 16 |
| 2 | −0.16119386 | 23 | −0.09590451 | 19 |
| 5 | −0.16444161 | 39 | −0.09827744 | 23 |
| 20 | not converged in 100 | | −0.10392563 | 35 |

There is no plateau. Energies with different $`s`$ must not be mixed.

## Limits

- Energies only. No gradients, properties, excited-state treatment or reference relaxation.
  Excited CASCI roots can be selected but were not tested.
- No perturbative triples. Ref. [1] defines a [T] correction with the three-body cumulant.
  ORCA 7 has none.
- At most 8 active orbitals by default (`max_cas`), exact integrals, real restricted orbitals.
- Ensemble averaging over $`M_S`$ is built in. A single $`M_S`$ component is not available.
- Small $`\Delta`$ and large $`s`$ can prevent convergence. Check `converged`.

## Sources

1. R. Feldmann, M. Reiher, J. Chem. Theory Comput. 20, 7126 (2024),
   [10.1021/acs.jctc.4c00679](https://doi.org/10.1021/acs.jctc.4c00679), read as
   [arXiv:2405.16139v2](https://arxiv.org/abs/2405.16139).
2. Szenes, Kayal, Sivalingam, Feldmann, Neese, Reiher, J. Phys. Chem. A 130, 1417
   (2026), [10.1021/acs.jpca.5c07588](https://doi.org/10.1021/acs.jpca.5c07588), read as
   [arXiv:2511.03567v1](https://arxiv.org/abs/2511.03567).
3. R. Feldmann, M. Mörchen, M. Reiher, ric-MRCC package 1.0.0,
   [10.5281/zenodo.11366736](https://doi.org/10.5281/zenodo.11366736), CC-BY-4.0. Used for the
   term filter and the curve energies. No code was copied, and the package was not run.
4. ORCA 7.0 manual, section 3.13.8.

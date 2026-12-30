# Frozen core orbitals of multireference references

The methods listed below freeze the first `nfrozen` (or `frozen`) orbitals of the
reference. `electrolites.frozen_core` diagnoses mixing with active orbitals. The caller can explicitly request a new reference and check the change in energy.

## The problem

The CASSCF energy does not change when an inactive orbital is rotated with an active orbital
that is doubly occupied. If the active space holds, for example, the 2s orbital of fluorine
in HF, the first orbital can become a mixture of 1s and 2s. The CASSCF energy shows no sign of it. The
correlation energy with a frozen core is then wrong, because a part of 2s is frozen and a part
of 1s is correlated. Setting `nfrozen=0` removes this particular frozen-space
ambiguity. An approximate treatment can still depend on the division between
inactive and active orbitals. For occupations below two the reference energy
itself can change.

## The check

The Fock matrix is diagonalized in the space of the frozen and the doubly occupied active
orbitals (occupation above 1.98). `mrci` checks before the active density is known and uses
all active orbitals. With the eigenvectors $`v_k`$ and the projector $`P`$ on
the frozen orbitals, the measure is the largest $`(v_k^T P v_l)^2`$ of two eigenvectors whose
eigenvalues differ by more than 1 Eh. For two orbitals rotated by the angle
$`\theta`$ it is $`\sin^2\theta\cos^2\theta`$. Pairs with close energies are ignored, so
localized or valence orbitals can still be frozen.

| Measure | Action |
|---|---|
| above 1e-2 | `ValueError` |
| above 1e-3 | `RuntimeWarning` |

Error of the frozen-core MRCI energy for HF, 6-31G, CAS(8,5):

| Reference | Measure | Error (mEh) |
|---|---:|---:|
| CASSCF at 1 Å | 3.9e-3 | 0.9 |
| CASSCF at 2 Å | 1.1e-3 | 0.2 |
| CASSCF at 3 Å | 0.19 | 30 |
| clean orbitals at 3 Å, 1s and 2s rotated by 0.05 | 1.7e-3 | 0.6 |
| the same, rotated by 0.1 | 6.8e-3 | 2.4 |

The check is part of `mrci`, `fic_mrci`, `fic_nevpt`, `dcdcas`, `ac0`, `caspt2_gpu`,
[`caspt2k`](M5_CASPT2K.md), `fic_nevpt2_gpu`, `sci_nevpt2` and `mrpt2_multistate`.

## Choosing the core orbitals

```python
from electrolites.frozen_core import separate_core
from electrolites.fic_mrci import fic_mrci

ref = separate_core(mc, 1)                     # lowest Fock eigenvectors
ref = separate_core(mc, 1, core=c1s)           # or closest to given orbitals (AO coefficients)
print(ref.e_tot - mc.e_tot)                    # price of the separation
fic_mrci(ref, nfrozen=1)
```

`separate_core` rotates only within the inactive and doubly occupied active orbitals and solves
the CASCI again, starting from the old states. The energy is unchanged if these orbitals are
exactly doubly occupied. For HF at 1 Å it rises by 0.03 mEh. Averaged states are supported.
The result is a CASCI for the new orbitals, not a new CASSCF minimum.

## Limits

- `separate_core` needs a PySCF CASCI or CASSCF object with restricted orbitals and a full CI vector.
- The thresholds are a choice based on the table above, not derived.
- The test cannot certify the chemical identity of a frozen shell. It can
  miss permutations of pure orbitals, mixing with other inactive orbitals,
  and mixing with partially occupied active orbitals.
- The returned object keeps the input solver type. Check convergence and
  compare both energies and state identities before using the new orbitals.
  A new orbital optimization can mix the orbitals again.

## Tests

`tests/test_frozen_core.py` checks detection and repair for seven methods, including
both CASPT2 models on CPU and GPU. It also tests the measure for two levels, the
dissociation limit of HF against the CISD energy of the atoms, state averaging and input checks.

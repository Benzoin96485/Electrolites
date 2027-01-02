# Valence magnetizability with scalar effective core potentials

A field-dependent nonlocal operator requires a choice of path. Pass
`ecp_path` explicitly for a molecular scalar ECP. The returned tensor
describes the electrons present in the calculation. No core
susceptibility, spin–orbit term or reconstruction of an all-electron
density is added. Magnetic response of the removed electrons can matter
even when the two paths agree.

```python
from pyscf import gto, scf
from electrolites.magnetizability import magnetizability

mol = gto.M(atom="I 0 0 0; H .21 -.17 3.04", unit="bohr",
            basis="def2-svp", ecp={"I": "def2-svp"})
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
for path in ("center", "straight"):
    result = magnetizability(mf, ecp_path=path)
    print(path, result["isotropic"], result["total"])
```

Use `scf.RHF(mol).to_gpu()` before `run` for a GPU reference. Field
derivatives of the ECP are built on the host. The orbital response uses
the reference backend. The [ordinary restrictions](M3_MAGNETIZABILITY.md#supported-range)
still apply. [Valence VCD](M3_VCD_ECP.md) uses the same path conventions
for the first field derivative. The current range is orbital shells
through g and semilocal channels through h.
It excludes spin–orbit channels, periodic pseudopotentials, X2C and
density fitting. Both choices can be combined with equilibrium C-PCM.

## Phase and derivatives

Let $r,u$ be the bra and ket coordinates, $A,B$ their basis centers,
$C$ the site of a semilocal ECP, and $\mathbf b$ the applied field.
Including the London phases on both orbitals gives
$\exp(i\mathbf b\cdot P/2)$ in atomic units. Combining the symmetric
gauge line integral with the orbital factors yields

$$
\begin{aligned}
P_\mathrm{center} &= (A-C)\times r-(B-C)\times u,\\
P_\mathrm{straight} &= A\times r-B\times u+r\times u,\\
P_\mathrm{straight}-P_\mathrm{center} &= (r-C)\times (u-C).
\end{aligned}
$$

The center path follows [Pickard and Mauri, Eqs. (12)–(15)](https://arxiv.org/pdf/cond-mat/0304115#page=3).
The straight segment follows [Ismail-Beigi, Chang and Louie, Eq. (18)](https://arxiv.org/pdf/cond-mat/0101383).
The difference vanishes for a local kernel. For a nonlocal kernel the
flux through the triangle can be nonzero even after the origin
dependence has canceled.

The first field derivative inserts $i P_a/2$ into the matrix element,
and the second inserts $-P_a P_b/4$. The
[implementation](../electrolites/_magnetic_ecp.py) expands in powers
of $r-A$ and $u-B$ and uses ordinary scalar Cartesian integrals with
angular momentum raised by at most two on each side. The radial
contractions are unchanged. The derivative of the Fock matrix enters
the coupled equations. The second derivative contributes to the
fixed-density energy curvature. Both terms must be included before
changing the sign from energy curvature to magnetizability. The
reported Langevin term uses the valence density. Its complement in the
total includes nonlocal contributions.

## Independent checks

The [finite-field test](../tests/test_magnetic_ecp.py) projects the
semilocal kernel onto pairs of angular directions at a shared radius,
evaluating a line integral for each segment. It uses 96 radial and
302 angular points and never raises a basis shell. Tests include
multiple contractions and spherical and Cartesian orbitals. Separate
checks use local-only potentials, rotated geometries and a translated
two-center ECP.

On small synthetic Li/H systems the total energy was recomputed
self-consistently at fields of 0, 0.005 and 0.01 a.u. With both paths,
the maximum difference between extrapolated and analytical directional
magnetizabilities was below $2.3\times10^{-8}$ a.u. for RHF,
unrestricted PBE0 and RHF in C-PCM.

## Comparison with ORCA 7.0.0

[Archived controls](../benchmarks/data/magnetizability_ecp_orca7.json)
use conventional RHF and def2-SVP, with 28 electrons removed on each
heavy site. Each entry was also repeated after translating all atoms by
$(2.8,-1.1,3.7)$ bohr. The table gives the original geometry, CPU
isotropic values and the largest absolute tensor-component differences
from ORCA, all in atomic units.

| Molecule | Center | Straight | Center error | Straight error |
|---|---:|---:|---:|---:|
| Rb⁺ | −4.2655997 | −4.3116728 | 2.2e−9 | 0.0461 |
| RbH | −6.2918665 | −6.3202593 | 2.6e−8 | 0.0475 |
| HI | −10.4302594 | −10.3253483 | 4.5e−8 | 0.1130 |
| InH | −4.3716581 | −4.2802113 | 1.1e−6 | 0.0995 |
| Rb₂ | −22.5732199 | −22.6492247 | 5.9e−7 | 0.0981 |
| TeH₂ | −10.5433882 | −10.4562500 | 4.3e−8 | 0.0937 |

Across all twelve calculations the SCF energy differences were below
$8.0\times10^{-11}$ hartree. For both paths, translation changed a
component by at most $1.6\times10^{-8}$ a.u. on CPU and
$1.6\times10^{-7}$ a.u. on A100. The largest CPU–GPU difference was
$2.4\times10^{-7}$ a.u. ORCA agrees with the center path to within
$1.1\times10^{-6}$ a.u. on both backends. Agreement identifies a
consistent numerical convention for these controls. It does not decide
which model is more accurate for an all-electron target. The K⁺ and K₂
tables of [van Wüllen (2012)](https://doi.org/10.1063/1.3694535)
have yet to be checked.

```bash
python -m pytest -q tests/test_magnetic_ecp*.py
python -m benchmarks.magnetizability_ecp
python -m benchmarks.magnetizability_ecp --gpu
```

To regenerate the archive use `--write-inputs DIR`, run each
`calc.inp` in its own folder, keep `calc.out` and `calc.property.txt`,
then use `--collect DIR`.

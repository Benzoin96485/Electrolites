# Native molecular GFN0-xTB (A12)

Use the [GFN0 driver](../electrolites/gfn0.py) for one-pass charge and
orbital solutions with an analytic nuclear gradient. The molecule supplies
coordinates, atomic numbers, charge and spin. Its AO basis is ignored.

```bash
# Python 3.10–3.12, NumPy < 2 with this dxtb release
python -m pip install '.[gfn]'
python -m electrolites.gfn0_data --download
```

```python
from pyscf import gto
from electrolites import xtb
from electrolites.gfn0 import GFN0

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
mf = GFN0(mol, device='cpu').run()
print(mf.e_tot, mf.components, mf.gradient())
print(mf.charges, mf.dipole(), mf.dispersion_charges, mf.mulliken_charges)
print(mf.mo_energy, mf.occupations, mf.make_rdm1(spin_resolved=True))

res = xtb.run(mol, 0, backend='native', grad=True)
assert abs(mf.e_tot-res.energy) < 1.e-11
```

The valence AOs use the shared [STO-nG implementation](../electrolites/_gfn_basis.py)
and data from the installed `dxtb`. The
[parameter reader](../electrolites/gfn0_data.py) accepts the original
[xTB v6.8.0 source archive](https://codeload.github.com/grimme-lab/xtb/tar.gz/refs/tags/v6.8.0),
SHA256 `73e3dc7d88b58309f35e7f3eab069cc3999a4211acd2ed98d768ffbd41c5acdf`.
On offline systems set `ELECTROLITES_GFN0_DATA` to a local copy. Explicit
download installs in `$XDG_CACHE_HOME/electrolites/xtb-6.8.0.tar.gz`,
defaulting to `~/.cache` for the cache root. Calculations read only named
numeric records, including the [internal GFN0 tables](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/xtb/gfn0.f90).
They never download data or execute the archive. Upstream xTB is
[LGPL-3.0-or-later](https://github.com/grimme-lab/xtb/blob/v6.8.0/COPYING.LESSER).
No xTB source code, executable or parameter file is bundled here.

For solutions see [GFN0/ALPB energies, derivatives and charge stability](M6_GFN0_ALPB.md)
and [the GFN0-specific xTB COSMO option](M6_GFN0_COSMO.md).

## Energy and derivative

The [model](../electrolites/_gfn0_model.py) follows
[Pracht, Caldeweyher, Ehlert and Grimme](https://doi.org/10.26434/chemrxiv.8326202.v1).
Conventions for the fitted Hamiltonian and finite-temperature energy follow
[xTB 6.8.0](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/peeq_module.f90).
All API energies are in Hartree, distances in Bohr and gradients in
Hartree/Bohr. The default 300 K is an electronic temperature.

Two independent electronegativity equalization (EEQ) problems use the
same total charge $Q$ but separate parameters. With widths $w_i$,
coordination numbers $c_i$ and diagonal hardnesses $\gamma_i$,

```math
J_{ii} = \gamma_i + \sqrt{2/\pi}/w_i,\qquad
J_{ij} = \frac{\operatorname{erf}(r_{ij}/\sqrt{w_i^2+w_j^2})}{r_{ij}},
\qquad u_i = \chi_i-\kappa_i\sqrt{c_i}.
```

```math
\begin{pmatrix}J&1\\1^T&0\end{pmatrix}
\begin{pmatrix}q\\\lambda\end{pmatrix}
=\begin{pmatrix}-u\\Q\end{pmatrix}.
```

The reported `charges` and origin-dependent `dipole()` use the GFN0
solution $q$ and $\sum_i q_i R_i$. The two-body D4 correction uses
`dispersion_charges` and electronegativity-weighted coordination numbers,
with dispersion coefficients from `tad-dftd4`. A third quantity,
`mulliken_charges`, is the population analysis of the occupied valence
orbitals. It is available separately because it does not enter either
charge solve.

Shell levels depend on $c_i$, $q_i$ and $q_i^2$. Interatomic matrix
elements multiply the AO overlap by the average level and the
angular, Slater, radial, electronegativity and element-pair factors.
The two hydrogen s shells are orthogonalized on the same atom.
One generalized eigensolve gives $H_0 C = SC\epsilon$. The two spin
channels share $C$ and $\epsilon$, with separately conserved
electron counts and Fermi occupations. For their sum density $P$,
the total free energy is

```math
F=\operatorname{Tr}(P H_0)-T S_\mathrm{el}
+q^T u+\tfrac12 q^T Jq+E_\mathrm{rep}+E_\mathrm{short}+E_\mathrm{D4}.
```

`components['hamiltonian']` is the trace and `components['entropy']`
is the signed $-T S_\mathrm{el}$. Their sum is the H0 term in the xTB
output. The Fermi energy convention uses $k_B=3.166808578545117\,10^{-6}$
Eh/K and $1$ Eh $=27.21138505$ eV. The short-range Gaussian correction
applies to unlike B through F pairs. Repeating the charge solve with a
Mulliken density would change this energy model.

At fixed spin counts the occupation derivative cancels against the
entropy derivative. With $W=C\operatorname{diag}(f\epsilon)C^T$, the
band term contributes $\operatorname{Tr}(P\,dH_0)-\operatorname{Tr}(W\,dS)$.
We differentiate through both constrained solves, explicitly retaining
the response of $H_0$ to $q$ and of D4 to its own charges. The EEQ
energy alone is stationary at fixed total charge. Treating all charges
as fixed would omit parts of both derivatives. PyTorch differentiates
the smooth geometry and overlap expressions with the converged
densities held fixed. PySCF contracts the overlap adjoint with exact AO
derivatives. The calculation avoids eigenvector differentiation inside
degenerate subspaces.

`device='cuda'` places the dense double-precision Hamiltonian, eigensolves,
charge solves, dispersion and their derivatives on the GPU. Integral
generation and contraction, parameter decoding and Fermi bracketing use
the CPU. The API returns NumPy arrays. The `accuracy` and `max_cycle`
options in `xtb.run` do not change this direct solver.

## Checks and limits

[120 reference records](../benchmarks/data/gfn0.json) use the standalone
`otool_xtb` 6.8.0 included in ORCA 7.0.0. They cover 34 molecules, atoms
and ions and one hydrogen-containing probe for each element H through Rn.
The 4f core convention can reverse valence parity relative to an
all-electron PySCF input. In those cases the probe contains two
lanthanide atoms. The set checks implementation conventions. Several
probes are deliberately strained and their assigned multiplicities
need not describe ground states.

| Maximum absolute difference | CPU | CUDA A100 |
|---|---:|---:|
| Total energy in Eh | 5.12e−9 | 5.12e−9 |
| Total energy excluding Cl⁻ and Mg²⁺ in Eh | 6.34e−11 | 6.34e−11 |
| Cartesian gradient in Eh/Bohr | 7.08e−11 | 7.08e−11 |
| Native gradient versus five-point directional difference in Eh/Bohr | 1.71e−11 | 7.53e−12 |
| EEQ charge in e | 4.96e−9 | 4.96e−9 |
| Dipole component in e Bohr | 4.99e−9 | 4.99e−9 |
| Fractional occupation in e | 5.01e−9 | 5.01e−9 |
| Orbital energy in eV | 2.16e−6 | 2.16e−6 |

Both devices replayed all 120 records and all 120 directional differences.
The dedicated tests also ran under Python 3.11 with CPU PyTorch 2.7.1.
The largest orbital error is the Li₂ virtual at +468.75 eV. All other
systems stay below 1e−7 eV. Orbital, population and dipole records
are printed with eight decimals. The four overlapping
[ORCA driver records](../benchmarks/data/xtb_orca7.json) agree with
native energies and gradients within 3.40e−11 Eh and 1.59e−11 Eh/Bohr.

For isolated Cl⁻ and Mg²⁺, the gas-phase electrostatic differences
are −5.115e−9 and −2.36e−9 Eh. Substituting the printed electrostatic
energies into $(\Delta E/(\kappa Q))^2$ gives $1.7765\,10^{-15}$ and
$1.7771\,10^{-15}$. Both are consistent with one floating-point
spacing at 8 in the
[coordination cutoff](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/disp/coordinationnumber.F90#L653-L666).
The native expression $-\log(1+\sigma(8)(e^{-c_\mathrm{raw}}-1))$
uses `log1p` and `expm1` and gives exactly zero at isolation.
No per-element energy shift is applied.

```bash
python -m benchmarks.gfn0 --fd
python -m benchmarks.gfn0 --device cuda --fd
python -m pytest -q tests/test_gfn0.py

# Fresh measurements or independent extraction of a completed directory
python -m benchmarks.gfn0 --run /path/to/otool_xtb --work /scratch/fresh \
    --jobs 4 --out /scratch/gfn0.json
python -m benchmarks.gfn0 --extract --work /scratch/fresh --out /scratch/check.json
```

Each run checks its input, release, termination, charge, spin, term sum,
energy and gradient geometry. Replay checks input hashes. `--fd` uses
the symmetric five-point formula at $h=0.001$ Bohr along a deterministic
unit displacement for every system. [Tests](../tests/test_gfn0.py)
also eliminate the charge constraint explicitly in diatomics, check
orbital residuals, degenerate OH entropy, rotations, permutations,
translation of an ionic dipole, and full water energy differences.

This is an isolated-molecule model without periodic images, external
ECPs, ghost atoms or a spin-polarization term. Invalid valence counts,
a near-singular AO metric and failed EEQ solves are rejected. A small
linear residual alone does not establish a chemically stable charge
distribution. The derivatives assume a fixed side of neighbor cutoffs
and a nonsingular solution. In particular, charge equilibration can
transfer fractional charge between far-separated fragments.

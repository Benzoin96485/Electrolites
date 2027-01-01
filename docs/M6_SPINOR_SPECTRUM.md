# A one-electron Dirac spectrum and signed sum rules

The [coupled solver](M6_SPINOR_VELOCITY.md) can treat many electrons.
For exactly **one** electron there is a shorter route. One dense
diagonalization gives the full spectrum, transition products and a reusable
frequency response without forming a two-electron tensor.

```python
from pyscf import gto
from electrolites import spinor_spectrum

mol = gto.M(atom="He 0 0 0; H 0 0 1.1", charge=2, spin=1,
            basis="cc-pvdz", verbose=0)
s = spinor_spectrum.one_electron(mol, pair=0, gpu=False)
print(s.energy, s.moments, s.residual, s.symmetry_error)
print(s.gap, s.multiplicity, s.strengths(), s.strengths("quadrupole"))
print(s.sum_rule(0), s.sum_rule(-2, negative=False))
q = s.response([0., .1, .2], damping=.002)
print(q.dipole_dipole, q.quadrupole_quadrupole, q.modified_velocity)
```

Use atomic units and the [same scalar electric fields](M6_SPINOR_MULTIPOLE.md)
as `x2c_spinor.solve`. The field origin is in bohr. Electronic energies
`epsilon` exclude the rest energy, while `energy` includes nuclear terms.
The AO family is restricted kinetic balance (RKB) for a point or finite
nucleus with no ECP. Host integral evaluation also serves `gpu=True`.
The eigensystem, transition products and frequency contraction in that
case use CUDA. Array-valued moments, gaps, residues, strengths and tensors
stay on the device. The dense solve scales cubically in the AO count,
with quadratic working storage. Budget in MB using `max_memory` on either
the spectral build or the subsequent frequency contraction.

## Signed line strengths

`pair` counts from zero among electronic Kramers pairs, above the
$-c^2$ separation in the shifted Hamiltonian. A degenerate initial
multiplet larger than a doublet is ambiguous and is rejected. The
unpolarized initial density has occupation one half on each partner.
Let $P$ project on those two columns and $Q_j$ on a whole final manifold.
The array `residue[j,a,b]` stores

$$
R_{ab,j}=\tfrac12\mathrm{Tr}(P O_a Q_j O_b),\qquad
g_j=E_j-\epsilon .
$$

The operators in order are $x,y,z$, optionally $xx,yy,zz,xy,xz,yz$,
then the three velocities $c\boldsymbol\alpha$. `moments` contains
only the electric total moments, including nuclei and electron charge.
A rotation of either pair cannot change the trace. The initial
multiplet itself is excluded. Within each energy manifold, `multiplicity`
counts spinors. The first `nnegative` groups are from the negative
continuum. The `negative=False` filter drops those groups only. Downward
electronic transitions from an excited pair retain their negative gaps.
The virtual space in this filter is defined by the one-particle
Hamiltonian. A self-consistent Fock projector can give a different
truncation even with one electron.

For $O=r$ use $f_j=(2/3)g_j\mathrm{Tr} R_{rr,j}$.
For $O=v$ replace $g_j$ by $1/g_j$ and use the velocity block.
For the rank-two spherical tensor the normalization is
$f_j=(3/5)g_j(\sum_{ab}R_{ab,ab,j}-\sum_{ab}R_{aa,bb,j}/3)$,
where the first sum counts each off-diagonal twice. `sum_rule(p)`
evaluates $\sum_j f_jg_j^p$ with signed denominators.
See [Tang et al., Eqs. (2)–(8)](https://arxiv.org/pdf/1205.6883#page=4)
and [the spectral moments](https://arxiv.org/pdf/1205.6883#page=5).
The default $p=-2$ gives the isotropic static susceptibility. Very high
positive moments are sensitive to the finite energy cutoff.

For $z=\omega+i\eta$ the regular response combines the two signs of
frequency explicitly. Time reversal selects $\Re R$ for like parities
with weight $w_j=2g_j/(g_j^2-z^2)$, and $i\Im R_{rv}$ with weight
$2z/(g_j^2-z^2)$ for `dipole_current`. `modified_velocity` uses
$w_j/g_j^2$ on $\Re R_{vv}$ and `length_velocity` uses $w_j/g_j$
on $\Im R_{rv}$. These expressions also apply at zero frequency. There
is no fitted diamagnetic constant. An undamped pole within $10^{-10}$
Hartree of the requested frequency raises an error. Strengths approaching
zero and very narrow splittings should be checked for basis convergence.

## Numerical controls

Large rest and kinetic energies can obscure small separations in a dense
eigensolve. After the usual RKB correction, neighboring pairs within
$\max(2\cdot10^{-6},2\cdot10^{-10}\max |E|)$ Hartree are rediagonalized
in a shifted Rayleigh–Ritz subspace using $HU-UE$. This width determines
where to refine, **not** which lines are combined. Adjacent doublets
are combined only at a relative gap tolerance of $10^{-10}$ with a
one-Hartree scale floor. `residual` is the norm for the initial pair.
`symmetry_error` reports the largest raw forbidden real or imaginary
component after grouping, before the parity selection in the response.
Individual line products can be less accurate than their integrals.

For $Z=40$ with 54 exponents from $10^{-4} Z^2$ to $10^8 Z^2$, the
A100 parity defect fell from 5.41 to $8.4\,10^{-11}$ with the shifted
solve. The scalar polarizability changed by less than $4\,10^{-20}$.
For the 45-exponent H calculation below, the residual parity leakage
is $1.2\,10^{-7}$ on the A100, so do not read all digits of individual
current products as significant. The independent tests use both members
of self-consistent H, H₂⁺ and HeH²⁺ determinants, all nine field
derivatives at nonzero fields, spherical-spinor matrix elements, and a
direct contraction of $r(H-\epsilon)r$ for the oscillator sum.
Projection of derivative AOs is checked against the full Cartesian
expression for both exact and deliberately perturbed coefficients.
Only three directional norms are needed in the optimized check.

## Hydrogenic audit

`benchmarks.spinor_spectrum` builds uncontracted even-tempered sets
with `n` exponents per angular momentum from $Z^2 10^{\rm low}$
to $Z^2 10^{\rm high}$. An independent radial calculation uses analytic
gamma integrals, unnormalized $r^l$ Gaussians and their kinetic partners.
For each of $\kappa=L,-L-1$ it solves the two shifted nonorthogonal
systems directly, with angular weight $|\kappa|/(2L+1)^2$. A separate
radial eigensum selects electronic levels only. Neither calculation uses
the molecular integrals. `--exact` optionally evaluates the independent
[closed form, Eq. (3.41)](https://arxiv.org/pdf/1602.00613#page=11)
with `mpmath` to 32 significant digits. The point nucleus and
$c=137.035999074$ match the CODATA 2010 rows of
[Table II](https://arxiv.org/pdf/1602.00613#page=51).

```sh
python -m benchmarks.spinor_spectrum --scan
python -m benchmarks.spinor_spectrum --n 45 --low -4 --ions 1 2 5 10 20 40 60 80 --exact
python -m benchmarks.spinor_spectrum --n 54 --low -4 --high 8 --ions 20 40 60 80 --gpu
python -m benchmarks.spinor_spectrum --n 45 --low -4 --rank 2 --exact
python -m benchmarks.spinor_spectrum --n 54 --low -3 --high 8 --ions 5 --exact
```

The following CPU and A100 checks use both signs of energy.

| Observable | Basis | Numerical check |
|---|---|---|
| 1s dipole, eight charges | 45, −4 to 6 | CPU vs A100 absolute difference ≤1.1e−13, radial vs either ≤9.5e−10 |
| $Z=80$ dipole | 45 then 54, −4 to 6 then 8 | Relative error against the closed form falls from 3.4e−6 to 9.0e−8 |
| H quadrupole | 45, −4 to 6 | 14.99882982323 vs 14.99882982285644, radial difference ≤3.8e−9 |
| H quadrupole | 54, −6 to 6 | 14.9988477155, excess 1.79e−5. Extremely diffuse tails amplify $r^2$ |
| H $S_1(0)$ | 36, −2 to 6 then 63, −8 to 6 | 0.002996 to 7.1e−11, electronic sum 0.99995563142 in the second set |

The Dirac double commutator vanishes in the complete space. A finite
RKB projection need not preserve that identity. Tightening the H upper
cutoff alone to $10^8$ leaves the length sum near 0.003. More diffuse
functions improve this sum but can degrade a higher multipole. Compare
[Tang et al., Tables I–II](https://arxiv.org/pdf/1205.6883#page=7).

### B⁴⁺ numerical discrepancy in a preprint

At $Z=5$, the signed value printed in
[Tang et al., Table IV](https://arxiv.org/pdf/1205.6883#page=9)
is 0.00719006146047617463. The analytical value from Eq. (3.41) is
0.007190061246047617462734…, also the value in the corresponding
[Szmytkowski and Łukasik table](https://arxiv.org/pdf/1602.00613#page=51).
The difference is $2.1443\,10^{-10}$. Inserting a digit 2 immediately
after 0.007190061 in the first sequence reconciles the printed digits.
Three checks favor a transcription issue in this entry.

1. At the other speed quoted in Table IV, 137.0359895, the same
   expression gives 0.007190061244659088, matching that column.
2. For 54 exponents, −3 to 8, the signed results are
   0.00719006124603655 (CPU) and 0.00719006124603641 (A100).
   Both lie within $1.2\,10^{-14}$ of the analytical value.
   At 45 exponents, −3 to 7, the absolute error is $9.3\,10^{-14}$.
3. The 54-exponent electronic-only result agrees with the printed
   electronic-only value within $7.4\,10^{-14}$. Thus a choice of
   continuum cannot explain the discrepancy.

The benchmark keeps the printed value in `DIPOLE`. Compare `paper`
with `exact_error`. This finding concerns the cited preprint only.

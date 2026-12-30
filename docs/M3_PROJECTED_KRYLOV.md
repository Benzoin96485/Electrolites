# Iterative projected response and CC adjoints

The [dense solver](M3_PROJECTED_RESPONSE.md) and the sparse solver use
the same real, spin-conserving CISDT, CCSDT or CCSDTQ equations. Use
`Krylov` for the dipole, the dynamic polarizability and dispersion
integrals. Use `Response` to extract all poles, eigenvector conditioning
and oscillator strengths. A converged linear equation alone cannot
diagnose a ground-state instability.

```python
from pyscf import gto, scf
from electrolites.ccsdtq import CCSDTQ
from electrolites import projected_response as pr, projected_grad as pg

m = gto.M(atom="O 0 0 0; H .03 1.42 -1.12; H .08 -1.45 -1.11",
          unit="Bohr", basis="6-31g", max_memory=12000)
mf = scf.RHF(m).run(conv_tol=1e-13, conv_tol_grad=1e-9)
cc = CCSDTQ(mf, frozen=1, device="cuda")
print(pr.estimate_krylov(cc))
cc.conv_tol, cc.conv_tol_residual = 1e-13, 1e-11
cc.run()
q = pr.Krylov(cc, tol=1e-10, max_space=32, max_cycle=160)
r = q.polarizability([0., .03, .15j, .04+.02j])
print(q.dipole, r["isotropic"], r["iterations"], r["residual"])
del q
g = pg.kernel(cc, solver="krylov", tol=1e-10)
print(g.dipole, g.fixed_dipole, g.de)
```

The CPU backend uses `device="cpu"` on the energy object. Both
`pr.polarizability(cc, freq, solver="krylov")` and
`pg.make_rdm12s(cc, solver="krylov")` select the iterative implementation.
Existing calls default to the dense solver. The frequency response and
`q.dipole` have fixed orbitals. `g.dipole` and `g.de` include the
[orbital response](M6_PROJECTED_GRAD.md). Frequencies, properties and
gradients are in atomic units.

[Electric quadratic response](M6_PROJECTED_QUADRATIC.md) reuses the
sparse tables and extends the iterative solves to the first
hyperpolarizability and the frequency derivatives of α and β.

## Sparse operators

Let $m$ include the reference and all projected excitations through
rank $p$. The ket length $k$ includes ranks through $p+2$. The host
forms the normal-ordered sparse Slater–Condon matrix $H$ of shape
$m\times k$ and the dipole derivatives $O_i$. Duplicate links
contribute to the same matrix element. For CC define $U$ and $V$
as excitation multiplication by $\exp(T)$ and $\exp(-T)$, respectively.
$U$ is $k\times m$ and $V$ is $m\times m$. Only nonzero excitation
splits are stored. For $B=VHU$ and $f=B e_0$, with $C(f)$ multiplication
by $f$, the Jacobian is

$$J=(B-C(f))_{1:,1:}.$$

The reference entry is removed *after* each action. Retaining
$C(f)$ includes the nonzero residual of the input state. The
adjoint equation uses $J^\mathsf{T}$ and right side $-B_{0,1:}^\mathsf{T}$.
For $L=(1,\lambda)$, the stationary determinant bra and ket are
$V^\mathsf{T}L$ and $Ue_0$. These two vectors suffice for densities
and gradients. A CISDT derivative can use the normalized variational
bra directly. For frequency response its adjoint residual is checked
and a linear solve used when the requested tolerance is tighter.

With the bilinear form $P(z)_{ij}=\langle z|\tau_i\tau_j|0\rangle$,
the projected CC Hessian action uses

$$K=(P(z)-P(L)B-B^\mathsf{T}P(L))_{1:,1:}.$$

The first $m$ entries of $z$ are $(B+C(f))^\mathsf{T}L$. For the
two extra ranks of $z$, apply the transpose of the exponential to
$H^\mathsf{T} V^\mathsf{T}L$. Only the identity and singles can multiply
a column of rank greater than $p$ without exceeding $p+2$. The sparse
algorithm never stores $B$, $J$ or $K$. The same contraction with
$O_i$ gives the field vectors of the [response equations](M3_PROJECTED_RESPONSE.md#from-the-residual-to-the-spectrum).

## Solves and memory

* Restarted GMRES uses the shifted orbital gaps on the right. Entries
  within $10^{-8}$ of zero are left unscaled. Every Cartesian component
  and shift has its own Arnoldi basis. A real sparse multiply acts on
  all columns, including the real and imaginary parts. At a purely
  imaginary frequency the opposite shift follows by conjugation.
* Two passes of orthogonalization and a small least squares problem
  on the host give a candidate. Only an explicit residual on the
  original equation can accept it. The relative denominator is the
  larger of the norm of the right side and $10^{-14}$. `max_space`
  is the restart interval. `max_cycle` limits total iterations per
  solve, including restarts. An unconverged solve raises an error.
  Reported iteration counts use distinct shifts in the first quadrant.
* On CUDA, sparse operators, bases, contractions and density arithmetic
  reside on the device. The host builds integer links and consolidates
  duplicates. The memory plan includes a reserve for sparse transposes
  and block vectors. It estimates array storage in decimal MB, excluding
  the existing calculation, runtime workspaces and subsequent density
  formation. `fields=False` estimates the stationary adjoint alone.
  `max_memory` limits the host. The CUDA check uses free device memory
  and the memory pool limit. Individual sparse link counts must fit in
  a signed 32-bit integer. Growth with active space remains steep.

## Independent checks

The [benchmark](../benchmarks/projected_krylov.py) recomputes the
projected energy at nine fixed-orbital fields with the active Fock
matrix shifted before the energy solver builds its spin tables.
It removes the reference constant and linear term analytically.
For the relaxed dipole and gradient it independently repeats the SCF
and correlated solves at two positive and two negative displacements.

CCSDTQ on an A100 with 6-31G, conventional integrals and a frozen 1s
orbital on N or O gives these absolute differences. The first two
memory columns are **device estimates**. The static response uses an
oblique field. The last column is in Eh/bohr.

| System | Amplitudes | Dense GB | Iterative GB | Static α | Fixed μ | Relaxed μ | Directional gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₆ RHF | 23,199 | 193.2 | 1.92 | 1.56e−9 | 5.43e−13 | 2.71e−10 | 3.82e−13 |
| H₂O RHF | 55,324 | 1430.1 | 8.82 | 1.14e−10 | 1.45e−12 | 3.70e−10 | 2.00e−11 |
| NH₂ UHF | 36,449 | 540.1 | 4.23 | 1.12e−10 | 1.48e−12 | 7.83e−11 | 4.65e−11 |
| NH₂ ROHF | 36,449 | 540.1 | 4.23 | 3.44e−11 | 2.92e−13 | 2.85e−11 | 1.29e−11 |

For water the static isotropic polarizability is 4.3278054064 a.u.
The four shifts took 24, 24, 20 and 24 iterations at $10^{-10}$.
For H₆ the CPU and CUDA tensors agree within $1.14\times10^{-13}$
a.u. across those shifts. Tests compare the Jacobian, transpose and
Hessian to their dense counterparts at arbitrary off-stationary
amplitudes, probe independent complex vectors and force restarts.

```sh
python -m pytest -q tests/test_projected_krylov.py
python -m benchmarks.projected_krylov --finite --dense --space 6
python -m benchmarks.projected_krylov --cases water ch2_rohf nh2 --fit def2-svp-ri --finite --dense --space 6
python -m benchmarks.projected_krylov --cases h6_631g h8 --methods ccsdtq --finite --compare
python -m benchmarks.projected_krylov --cases water_631g nh2_631g nh2_631g_rohf --memory 21800 --methods ccsdtq --gpu --finite
```

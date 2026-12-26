# F07. Bounded class H contractions and ordered projection checks

The [local NEVPT2 implementation](M5_DLPNO_NEVPT2.md) has two separate
controls for class H. The canonical contraction measures the complete
RI limit at fixed orbitals. The ordered equations measure the projected
term in exactly the retained pair spaces, before adding any tail.
The [separated-fragment study](M5_DLPNO_NEVPT2_H.md) describes why
both matter for comparisons to ORCA 7.0.0.

## Canonical RI calculation with a tiled H term

On a density-fitted PySCF reference `mc`, the following two calls differ
only in the H contraction. They both use the reference auxiliary basis
and a host table of whitened three-index factors.

```python
from electrolites.dlpno_nevpt2 import canonical_ri_limit

packed = canonical_ri_limit(mc, nfrozen=1)
tiled = canonical_ri_limit(mc, nfrozen=1, h_backend="cpu", h_workspace_mb=16)
assert abs(packed.e_corr - tiled.e_corr) < 1e-10
print(tiled.h_plan)
```

`h_backend="gpu"` moves the tiled H contractions to CuPy. The remaining
classes stay on the host. `active_backend` controls the active algebra
separately. A complete two-channel metric and zero active shifts are
checked before using this contraction. The default `h_backend=None`
uses packed spin channels, including any truncation of that metric.

Let $K=(ia|jb)=\sum_P B_{iaP} B_{jbP}$, $K'=(ib|ja)$ and
$d=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j$. The sources for ordered
indices are

$$
b_+=(K+K')/2,\qquad b_-=\sqrt{3}(K-K')/2.
$$

Summing $-b^2/d$ over both channels and ordered tuples equals the
spin-summed $-\sum K(2K-K')/d$. The squared first-order norm uses
$b^2/d^2$. The implementation recomputes the residual $d(b/d)-b$
for each channel. The squares are invariant under swapping either
holes or virtuals, so there is one tile per unordered pair of hole
blocks and unordered pair of virtual blocks. Distinct blocks on either
axis contribute multiplicity two on that axis. A diagonal block
already contains both orders. When one axis is diagonal, $K'$ is a
transpose of the same tile. Otherwise both products are calculated.

For $q=n_i^\mathrm{tile}n_a^\mathrm{tile}$ and an auxiliary panel
of width $p$, the FP64 work-array budget in bytes is

$$
8(2qp+6q^2+2q+16).
$$

This covers two factor panels, six square matrices, two gap vectors
and scalar storage. A GPU run also uses a host staging array of
$8qp$ bytes. The auxiliary dimension can itself be streamed. A left
panel that is unchanged across hole blocks is reused. `h_workspace_mb`
defaults to 256 decimal MB and bounds these explicit work arrays on
the chosen backend. BLAS and runtime workspace, allocator rounding,
the input RI table and arrays for the other classes are separate.
The host RI fit and active-space costs still limit the total system
size.

### Fixed-orbital controls

```sh
python benchmarks/dlpno_nevpt2_tiled.py --check-host
python benchmarks/dlpno_nevpt2_tiled.py --suite rijk --check-host --workspace 0.007 1
python benchmarks/dlpno_nevpt2_tiled.py --suite water81 --memory 8500 --workspace 16 --gpu
python benchmarks/dlpno_nevpt2_tiled.py --suite water81 --memory 8500 --workspace 64 128 --gpu
```

The driver compares all eight energies against the ORCA 7.0.0 RI-FIC
archives. It checks the norm and energies against the packed calculation
when `--check-host` is set, or against the first tile plan otherwise.
`--memory` controls the host CAS reference and RI allocations. The
81-atom case needs adequate host RAM and scratch.

With CH₂ and 26 water molecules the host RI table covers 106 unfrozen
inactive orbitals, 2 active orbitals, 513 virtuals and 3,049 auxiliary
functions. The table stores 169,585,380 FP64 values. The timings below
use an A100 and six host threads on a shared node. The total starts from
the fitted CAS object. The pool column reports bytes held by a dedicated
CuPy pool after the run, including device allocator overhead. Neither
that measurement nor the explicit budget counts CUDA context or BLAS
workspace.

| Budget (MB) | Hole × virtual tile | Tiles | Explicit bytes | Pool bytes | H (s) | Total (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 × 260 | 17,013 | 15,932,928 | 16,514,048 | 35.34 | 54.39 |
| 64 | 1 × 513 | 5,671 | 37,666,640 | 39,813,120 | 12.03 | 30.57 |
| 128 | 2 × 513 | 1,431 | 100,597,376 | 109,060,096 | 4.63 | 23.03 |

All three choices give $E_H=-5.284352171072$ and
$E_2=-5.324904994087$ Eh with H residual below $2\times10^{-16}$.
The variation in energy is below $3\times10^{-14}$ Eh. The largest
class difference from ORCA RI-FIC is $3.38\times10^{-9}$ Eh. This
control is independent of the local pair approximation. In particular,
reducing the explicit budget to 16 MB still requires over 16 MB of
available device memory.

## Ordered equations in local spaces

[The audit](../benchmarks/dlpno_nevpt2_ordered.py) takes the localized
occupied orbitals and retained pair spaces from the production solver.
It rebuilds the reference density and Fock matrices and forms the
integral source using a dense AO fit. This also checks the production
sparse RI transformation on cases where the local solver selects that
storage. The audit shares the choice of domains and fitting centers.
It cannot test the optimality of those choices.

Each PNO span is rotated by a seeded random orthogonal matrix. Both
hole orders have distinct unknowns, with no parity factors or pair
multiplicities. Let $U_{ij}$ denote the rotated PNOs in the common
virtual basis, $S_{ij,kl}=U_{ij}^T U_{kl}$, and
$L_{ij}=U_{ij}^T F_v U_{ij}-(F_{ii}+F_{jj})I/2$. Each source
$K_{ij}$ is the ordinary Coulomb integral in this basis. The equations
solved by SciPy conjugate gradients are

$$
\begin{aligned}
-K_{ij}
=&\,L_{ij}X_{ij}+X_{ij}L_{ij}^T\\
&-\sum_{k\ne i} F_{ik} S_{ij,kj}X_{kj}S_{ij,kj}^T\\
&-\sum_{k\ne j} F_{jk} S_{ij,ik}X_{ik}S_{ij,ik}^T.
\end{aligned}
$$

Only retained pairs and Fock couplings enter the sums. Each local
Sylvester equation supplies a preconditioner by diagonalization of
$L_{ij}$. The audit checks $X_{ij}=X_{ji}^T$ and the true residual,
then evaluates $\sum_{ij} K_{ij}:(2X_{ij}-X_{ij}^T)$. No PNO or
dipole tail is included. Overlaps beyond the host cache are recomputed
on demand. Tiny tests also assemble the full Kronecker sum and project
it explicitly.

```sh
python benchmarks/dlpno_nevpt2_ordered.py
python benchmarks/dlpno_nevpt2_ordered.py --suite water
python benchmarks/dlpno_nevpt2_ordered.py --suite water81 --memory 8500
```

For `x9.5`, Default, Projection, ProjectionAll, CompletePAO and
GlobalRank all agree with the packed solution to within
$4\times10^{-15}$ Eh. Projection gives −0.254953168779 Eh. ORCA
reports −0.326192303874 Eh. Switching off either PAO or pair
screening brings the absolute difference below $3\times10^{-11}$ Eh.

| Default control | Ordered amplitudes | Directed links | Projected H (Eh) | Absolute difference from packed (Eh) | True residual |
|---|---:|---:|---:|---:|---:|
| CH₂ + 3 waters | 20,922 | 1,304 | −0.657092062881 | 6.6e−15 | 7.1e−13 |
| CH₂ + 8 waters | 58,891 | 7,504 | −1.662599763565 | 4.1e−14 | 1.9e−13 |
| CH₂ + 26 waters | 223,999 | 54,052 | −5.282720451550 | 1.6e−14 | 3.4e−13 |

The 81-atom ordered audit used 7,891,408 bytes of cached overlaps.
The maximum transpose error was $6.94\times10^{-18}$. The reported
ORCA projected H lies 0.54584465435 Eh below this solution. Together
with the independent [variational bound](M5_DLPNO_NEVPT2_H.md), this
rules out packed spin normalization and residual convergence as
explanations for the observed excursion in these tests. The cause
inside ORCA remains unknown.

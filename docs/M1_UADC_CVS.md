# Molecular CVS-IP-UADC(2) and XPS (G12)

`electrolites.uadc_cvs.CVSIP` computes vertical core ionization energies,
Dyson orbitals and pole-strength spectra for a real, canonical molecular
UHF reference. The core-valence separation (CVS) approximation removes
the coupling between configurations with a selected core hole and
configurations containing only other holes. It allows a lowest-root
solver to reach a specified ionization edge directly. For neutral
absorption with an excited electron in the virtual space, use
[CVS-EE-UADC(2)](M1_UADC_XAS.md).
For a closed-shell RHF reference, [CVS-IP-RADC(2)](M1_RADC_CVS.md)
returns one spin-summed line per doublet.
For spin-resolved energy derivatives see [UADC gradients](M3_UADC_GRAD.md).
For adaptive windows on CPU or CUDA, see [CVS-IP windows](M3_ADC_CVS_IP_WINDOW.md).

This is an extension to [GPU UADC](M1_UADC_GPU.md).
[ORCA 7.0 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
documents closed-shell ADC2, density fitting and EOM-like transition
moments. It explicitly excludes core targeting in ADC2. This implementation
uses conventional or [fitted integrals](M1_ADC_DF.md) and the unrestricted intermediate-state
representation (ISR). [CVS-IP-EOM-CCSD](M3_CVS.md) is a separate method.

## Example

The hydroxyl radical has a doublet UHF reference. The first two roots
remove electrons of opposite spin, with different ionization energies.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from electrolites.uadc_cvs import CVSIP

mol = gto.M(atom='O 0 0 -.4846431965; H 0 0 .4846431965',
            spin=1, basis='aug-cc-pvdz', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
ip = CVSIP(mf, ncvs=1)
e, u, poles, (xa, xb) = ip.kernel(nroots=3)
print(e * HARTREE2EV, poles, ip.spin_channels)
dyson_a, dyson_b = ip.compute_dyson_mo()
weights_a, weights_b = ip.one_hole_weights()
grid = np.linspace(540., 547., 1401)
xps = ip.spectrum(grid, fwhm_ev=.30)
alpha = ip.spectrum(grid, fwhm_ev=.30, spin='alpha')
```

### Select an orbital space

- Choose **one** selector. `ncvs=k` selects the first `k` occupied
  alpha and beta orbitals. This follows the
  [PySCF ADC convention](https://pyscf.org/user/adc.html) on all-electron
  references. Check the MO character first. The code uses the supplied
  occupied order without sorting or assigning atoms.
- `core_orbitals=([1], [1])` selects only MO 1 of each spin.
  For energy-ordered CO with O 1s at 0 and C 1s at 1,
  `ncvs=2` includes **both** edges and usually gives the C edge first.
  The explicit selection defines a different projector from `ncvs=2`.
  Each spin needs a nonempty list of distinct occupied indices. The two
  lists may differ. The `core_orbitals` property returns them sorted.
- All indices refer to the **original zero-based MOs before freezing**.
  Default calculations correlate all occupied orbitals. `frozen` has the
  same meaning as for UADC. A selected core orbital cannot be frozen.
  For example, `CVSIP(mf_co, core_orbitals=([1], [1]), frozen=1)`
  freezes MO 0 of both spins, removing it also from the ground-state
  correlation. Changing either orbital selection requires a new solver.
- `nroots` counts the lowest energies over both removal channels.
  `spin_channels` specifies the spin removed from the reference, hence
  the change in spin projection. UHF states can have spin contamination.
  The total spin of the final state is undetermined. To compare exactly
  degenerate states, request the entire group and sum its pole strengths.

## Projected equations

[de Moura and Sokolov, §§2.2 and 3, Fig. 2](https://arxiv.org/pdf/2112.00505#page=3)
use the same CVS selection for the molecular single-reference and
multireference calculations. By default a retained configuration has **at least
one** selected hole. This includes double core holes. The ground-state
amplitudes use the full active space. This implementation uses the
single-reference strict second-order truncation.
Set `include_double_core=False` to keep exactly one selected hole, or
`correlate_core=False` to exclude selected holes from the perturbative
reference. Both controls are available on `CVSIP` and the window solver.

Let $Q$ contain unit columns for the selected configurations in the full
active UADC IP basis. For a unit vector $y_k$ in the reduced space,

```math
 Q^T M Q y_k=\omega_k y_k,\qquad U_k=Qy_k,\qquad
 X^s_k=T^s U_k,\qquad P_k=\sum_{s,p}|X^s_{pk}|^2 .
```

Here $M$ uses positive ionization energies $E_k(N-1)-E_0(N)$ and
$T^s$ is the IP transition matrix for spin $s$. The external index $p$
ranges over **all active orbitals** of this spin. See
[Banerjee and Sokolov, Eqs. (15)–(17), (44) and (45)](https://arxiv.org/pdf/2012.06714).
The AO Dyson coefficients are $C^s X^s_k$. Their squared AO-overlap
norms sum to $P_k$ without an extra factor of two. The columns returned
by `one_hole_weights()` contain the squared 1h components for each
selected MO. These are wavefunction diagnostics. Pole strengths also
contain transition-matrix and satellite contributions.

For a full width $w$ in eV, `spectrum` evaluates a sudden-approximation
XPS envelope on a real eV grid with $\gamma=w/2$,

```math
 A(E)=\sum_k\frac{P_k\gamma}{\pi[(E-\omega_k^{\rm eV})^2+\gamma^2]} .
```

The result has units of pole strength per eV. Each Lorentzian integrates
to its pole strength on the whole real line. A finite grid truncates
tails. Only computed roots contribute, with optional filtering by
`spin='alpha'` or `'beta'`. There is no fitted shift, continuum matrix
element, absolute cross section, spin-orbit splitting or vibrational
structure. Orbital relaxation and shake-up satellites can require a
higher ADC order.

## Device and solver boundaries

The six IP blocks hold alpha and beta 1h amplitudes, then 2h1p
configurations in particle / first-hole / second-hole spin order
$aaa$, $bba$, $aab$, $bbb$. These correspond to the `aaa`, `bab`,
`aba` and `bbb` slices of
[PySCF's full IP action](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/uadc_ip.py#L535-L551).
Same-spin holes use the strict lower triangle. The first mixed-spin
hole has the particle spin. For $n_s$
active occupied orbitals, $c_s$ selected orbitals and $v_s$ virtual
orbitals, the projected 2h1p counts for particle spin $s$ are

```math
 v_s\left[\binom{n_s}{2}-\binom{n_s-c_s}{2}\right],\qquad
 v_s[n_s n_{\bar s}-(n_s-c_s)(n_{\bar s}-c_{\bar s})].
```

- `configuration_indices` lists the retained full IP rows in increasing
  order. The returned column eigenvectors and optional guesses use the
  **full active IP length**. Output rows outside CVS are zero. Guesses
  must be independent after projection. Choosing all active occupied
  holes recovers the ordinary UADC IP calculation.
- The two removal sectors are solved separately on the GPU using the
  [UADC solver](M1_UADC_GPU.md). A projected sector of dimension at most
  512 uses direct diagonalization. Larger sectors use symmetric
  Davidson. The residual norm measures $Q^T(MU_k-\omega_k U_k)$.
  The excluded valence part of the full residual can be nonzero.
- The host constructs the index lists and evaluates the final line
  profile. Iterative vectors occupy the reduced space. The integral
  transformations, MP2 amplitudes, diagonal, sigma action, properties
  and densities still use the full active UADC device tensors. The
  projector does not remove their memory cost. Only one GPU is used.
- Properties are enabled by default. `compute_properties=False` skips
  transition moments and returns `None` for strengths and amplitudes.
  `approx_trans_moments=True` omits second-order singles from transition
  moments. Unrelaxed `make_rdm1` and `make_ref_rdm1` require full moments
  and use the UADC effective operators
  ([Stahl et al., Eqs. (20)–(26)](https://arxiv.org/pdf/2204.13164)).
  AO densities include frozen occupied electrons by default.
- UADC's UHF, gap and integral restrictions apply. This interface has
  no ADC(2)-X, ADC(3), multireference, EA, EE or
  periodic CVS mode.

## Numerical checks

### Molecular K edges from published calculations

The controls below use the **SR-ADC(2)** column in
[de Moura and Sokolov, PCCP 24, 4769 (2022), Table 1](https://arxiv.org/pdf/2112.00505#page=6)
([journal article](https://doi.org/10.1039/D1CP05476G)).
The geometries are from [Liu et al., Table S1](https://doi.org/10.1021/acs.jctc.8b01160.s001)
in bohr. Following [Liu et al., computational details](https://backend.orbit.dtu.dk/ws/portalfiles/portal/167471468/berat_acs.jctc.8b01160.pdf),
the benchmark takes a closed-shell spin-free X2C one-electron SCF reference
and converts it to identical alpha and beta orbitals. It uses CFOUR's
recontracted cc-pCVTZ-X2C basis on C, O and F and cc-pVTZ-X2C on H.
The core electrons remain correlated. Both removal spin partners are
requested in each calculation.

| Molecule and edge | `ncvs` | Published (eV) | A100 (eV) | Pole per spin |
|---|---:|---:|---:|---:|
| HF, F 1s | 1 | 691.99 | 691.991312 | 0.781694 |
| H₂O, O 1s | 1 | 538.68 | 538.684088 | 0.772567 |
| CO, O 1s | 1 | 540.95 | 540.949731 | 0.756597 |
| CO, C 1s | 2 | 298.58 | 298.575055 | 0.824392 |

All four results reproduce the published values at the displayed
0.01 eV precision. At the same SCF reference the largest differences
from a native PySCF CVS-IP solve were below $5.4\times10^{-14}$ Eh in energy
and $1.9\times10^{-14}$ in pole strength. This comparison tests the
implementation. The paper reports discrepancies of the approximation
itself from experiment and higher-level methods.
Here X2C enters through the SCF orbitals and orbital energies. The
two-electron part uses the same conventional Coulomb integrals as the
nonrelativistic runs.

### Open shells and independent projected matrices

[The small-system benchmark](../benchmarks/uadc_cvs.py) expands
spin orbitals from AO integrals, antisymmetrizes in physicists' order
and evaluates first-order doubles and second-order singles directly.
For each retained 2h1p column $(a,j,k)$ the diagonal is
$\epsilon_a-\epsilon_j-\epsilon_k$ and its coupling to a selected
hole $i$ is $-\langle jk\Vert ai\rangle$. The 1h matrix includes
the symmetrized second-order correction. These equations and the
transition matrix are independent of the production index generator
and of the PySCF ADC kernels.

- CPU checks compare each secular and transition matrix element with
  the corresponding rows and columns of the **full IP** problem.
  They also diagonalize all columns of PySCF's **specialized CVS**
  operator, whose vector packing differs. The comparison uses every
  eigenvalue and the summed strength of each degenerate cluster.
- NH₂ (doublet), CH₂ (triplet) and CO (singlet) with STO-3G have
  59, 60 and 214 projected states. With PySCF 2.13.0 the largest
  matrix-element discrepancy was below $10^{-13}$ and all 333
  eigenvalues agreed within $10^{-12}$ Eh. On an A100-SXM4-40GB
  with CuPy 14.0.1 and GPU4PySCF 1.8.1, the lowest six roots of each case had
  independent residuals below $10^{-12}$ Eh. Excluded components were exactly zero.
- The CPU check uses the [explicit AO transformation](../benchmarks/uadc.py)
  for the ground amplitudes. In particular, the packed CH₂ mixed-spin
  `OVvv` has shape `(3, 4, 3)`. PySCF 2.13.0 can decode the first
  length-three axis as the triangular pair and fail during the singles
  contraction. The explicit transformation avoids that ambiguity.
  The reference CVS operator itself remains unchanged.
- Tests also compare aug-cc-pVDZ energies, pole strengths and unrelaxed
  $\langle r^2\rangle$ with fixed [OH](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/test/test_uadc/test_ip_cvs_OH.py)
  and [N₂](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/adc/test/test_uadc/test_ip_cvs_N2.py)
  reference results. OH gives 542.836374 eV (beta) and 544.245481 eV
  (alpha) at the first two poles. N₂ has 1,367 configurations per
  spin and exercises Davidson. Its lowest pair is at 411.512629 eV.

## Reproduction

Run from the repository root with PySCF 2.13.0 and, for the device
checks, the [UADC dependencies](M1_UADC_GPU.md).

```bash
python -m benchmarks.uadc_cvs --cpu-only
python -m pytest -q tests/test_uadc_cvs.py
python -m benchmarks.uadc_cvs
python -m pytest -q tests/test_uadc_cvs_gpu.py tests/test_uadc_inputs.py tests/test_uadc_gpu.py
```

The [optional K-edge benchmark](../benchmarks/uadc_cvs_x2c.py) reads
four local pages of [CFOUR's basis tables](https://cfour.uni-mainz.de/cfour/index.php?n=Main.RecontractedCorrelation-consistentBasisFunctions).
A reproducible download and invocation are

```bash
basis_dir=$(mktemp -d)
for element in Hydrogen Carbon Oxygen Fluorine
do
    curl -fsSL "https://cfour.uni-mainz.de/cfour/index.php?n=Main.$element" -o "$basis_dir/$element.html"
done
python -m benchmarks.uadc_cvs_x2c "$basis_dir"
```

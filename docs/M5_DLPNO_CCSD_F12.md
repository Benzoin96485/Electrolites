# Closed-shell DLPNO-CCSD(T)-F12

[DLPNOF12](../electrolites/dlpno_f12.py) accepts a completed closed-shell
DLPNO-CCSD or DLPNO-CCSD(T) calculation. The explicit-correlation energy
is the perturbative CCSD(2)F12 correction with fixed geminals and
$\Lambda\simeq T^\dagger$. It uses the converged CCSD amplitudes once.
The conventional triples contribution passes through unchanged.

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno_f12 import DLPNOF12

cc = DLPNO_CCSD_T(mf, pno='tight', triples='t0', auxbasis='cc-pvtz-ri')
cc.kernel()
f = DLPNOF12(cc, cabs='cc-pvdz-f12-optri', gamma=.9, approximation='D').run()
print(f.e_dlpno, f.e_f12, f.e_cabs, f.e_t, f.e_tot)
```

See [the spin-resolved implementation](M5_UDLPNO_CCSD_F12.md) for
ROHF and quasi-restricted high-spin orbitals.

## Equations and scope

The [2017 paper](https://doi.org/10.1063/1.4979993) was checked via the
author's [dissertation, chapter 4, pp. 91–101](https://vtechworks.lib.vt.edu/bitstream/handle/10919/82000/Pavosevic_F_D_2018.pdf#page=113).
Equations (4.1)–(4.10) define the reference, perturbed state, projection
and spin weights. Equations (4.11)–(4.19) give the closed-shell energy
and standard approximation. Section 4.2.1, p. 99, limits F12 to **strong
CC pairs** with DOI strictly greater than 30 times `T_CUT_DO_IJ`.
Equations (4.26)–(4.27) describe the singles-transformed orbital.
[Kumar, Neese and Valeev, manuscript pp. 6–9](https://arxiv.org/pdf/2008.03237#page=10)
([JCP 153, 094105](https://doi.org/10.1063/5.0012753)), Eqs. (1)–(23)
and the spin decomposition immediately following them, also give the
$T^\dagger$ approximation and the singles terms.

The printed $i<j$ in dissertation Eq. (4.11) needs care. A spatial
orbital $i$ has an allowed opposite-spin pair $i\alpha,i\beta$.
The spin-orbital formula includes it. With ordered spatial pairs the
multiplicities in a loop over $i\le j$ are one for $ii$ and two for
$ij$ with $i<j$. Suppressing $ii$ would give a zero correction for H₂.
The one-pair calculation, comparison with a full spatial tensor, and
ten F12 pairs for four active occupied orbitals of water in ORCA all
check this interpretation.

Use $w$ and $Q$ of [DLPNO-MP2-F12](M5_DLPNO_F12.md). The amplitude-free
terms $2V$, $B$ and $X_F$ and the global CABS singles use the same
equations. The dissertation uses D. C here substitutes Eq. (21) of
[Pavošević et al. (2016)](https://doi.org/10.1063/1.4945444) and the
full singles Fock matrix, as checked against ORCA. Both use the
standard approximation (SA) in the terms involving CC amplitudes.
For an ordered spatial pair define

$$
V_{pq}^{\rm SA}=\langle pq|r_{12}^{-1}|w_{ij}\rangle
    -\sum_{rs\in\mathrm{OBS}_{ij}}\langle pq|r_{12}^{-1}|rs\rangle w_{rs},
\qquad \bar V=2V-V^{\mathsf T},\quad
\bar t_{ij}=2t_{ij}-t_{ij}^{\mathsf T}.
$$

The $ma'$ and $a'm$ products stay in the projector for the amplitude-free
terms. SA omits those subtractions only in $V^{\rm SA}$. The following
increments are summed over ordered pairs.

$$
\begin{aligned}
e_\mathrm{coupling} &= 2\sum_{ijab}\bar t_{ij}^{ab} C_{ab}^{ij},\\
e_\mathrm{doubles} &= 2\sum_{ijab}\bar t_{ij}^{ab} V_{ab}^{\rm SA},\\
e_\mathrm{singles} &= 2\sum_{ija}(t_i^a\bar V_{aj}^{\rm SA}
                                      + t_j^a\bar V_{ia}^{\rm SA}).
\end{aligned}
$$

The implementation forms the orbital $|i^t\rangle=\sum_a t_i^a|a_{ii}\rangle$
in the diagonal pair's own PNO space, retaining components outside the
$ij$ PNOs. The closed singles term uses
$(2-P_{12})(3+P_{12})/8=(5-P_{12})/8$. The doubles contraction is
blocked over the three-index Coulomb integrals. Neither the product
$t_i^at_j^b$ nor relaxation of CCSD amplitudes enters this correction.

All energies are in hartree. `pairs` provides the same fields as in
the MP2 path plus `coupling`, `singles` and `doubles`. In particular
`e_singles` involves the CCSD amplitudes and `e_cabs` corrects the SCF
energy.

```text
e_f12  = e_2v + e_b - e_xf + e_coupling + e_singles + e_doubles
e_corr = e_dlpno + e_f12 + e_t
e_tot  = mf.e_tot + e_corr + e_cabs
```

The all-electron RHF, dense integral, uniform threshold and memory limits
of the [MP2 path](M5_DLPNO_F12.md) apply. The CC reference can obtain
PNOs from semicanonical or iterated MP2. This implementation covers the
closed-shell correction only. It does not implement the open-shell
spin intermediates, canonical CC-F12, F12a/b, F12*, scaled triples,
F12 gradients or independent singles PNOs. Triples were tested with T0.

## Validation

The [tests](../tests/test_dlpno_ccsd_f12.py) independently assemble
four-index fitted Coulomb integrals. For water in the untruncated limit
they contract all ordered spatial pairs with canonical PySCF DF-CCSD
amplitudes. The three increments separately agree to $2\times10^{-9}$
Eh and the total energy to $4\times10^{-9}$ Eh for C and D. With
truncated PNOs a second test embeds every amplitude into the full
orbital space. It checks all three increments within $10^{-10}$ Eh.
Projecting the external singles down to the $ij$ space changes their
contribution by more than $10^{-7}$ Eh in this test.

Other tests cover weak-pair exclusion, blocked contractions, unchanged
T0, zero geminals, and two H₂ molecules at 50 Å. The CPU and 40 GB
A100 agree component by component within $10^{-8}$ Eh for C and D,
including T0 and the full energy.

### ORCA 7.0.0 comparison

The [benchmark](../benchmarks/dlpno_ccsd_f12.py) uses the
[archived results](../benchmarks/data/dlpno_ccsd_f12_orca7.json)
and the same geometries and bases as the MP2 controls. With the domain
cuts off, the A100 run covered 24 C/D and PNO threshold combinations.
The table reports differences in Eh, Electrolites minus ORCA. The
doubles column includes coupling.

| Molecule | TCutPNO | Δ CCSD | Δ doubles | Δ singles | Δ F12 |
|---|---:|---:|---:|---:|---:|
| H₂O | 0 | +1.2e−7 | −6.9e−9 | −2.0e−8 | −2.6e−8 |
| (H₂O)₂ | 0 | +9.9e−8 | −3.2e−9 | −2.5e−8 | −3.1e−8 |
| CH₃OH | 0 | +1.5e−7 | −1.8e−9 | −3.8e−8 | −4.2e−8 |
| H₂O | 1e−6 | +8.2e−6 | −9.7e−7 | −8.3e−5 | −8.4e−5 |
| (H₂O)₂ | 1e−6 | +4.2e−5 | −4.2e−6 | −1.2e−4 | −1.3e−4 |
| CH₃OH | 1e−6 | +1.1e−4 | −7.8e−6 | −1.0e−4 | −1.1e−4 |

ORCA prints $B-X_F$ as `Total T*B*T`, $2V$ as `Total V*T MP2`,
and the cumulative V terms before and after singles as
`Total V*T CCSD without S` and `Total V*T CCSD with S`.
The increment between the last two isolates singles. The F12 correction
is the sum of `T*B*T` and the final V term. For the conventional CCSD
energy, use `E(CORR)(corrected)` when present to include weak pairs and
PNO truncation.

[Sixteen new native controls](../benchmarks/data/dlpno_ccsd_f12_controls_orca7.json)
check the printed terms. Explicitly setting `UseFullLMP2Guess false`
with `TCutPNOSingles 0` reproduces all six archived C/D water cases at
TCutPNO = 0, 1e−8 and 1e−6 to the printed precision. As described in
[ORCA 7 §3.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html),
TightPNO otherwise requests the iterative guess. The single-excitation
PNOs have a separate selection. The following D results use water at
TCutPNO = 1e−6.

| ORCA guess | TCutPNOSingles | PNO count | $2V$ | $B-X_F$ | Singles | F12 |
|---|---:|---:|---:|---:|---:|---:|
| semicanonical | 0 | 265 | −0.126589596 | 0.074900104 | 0.000721758 | −0.035810772 |
| semicanonical | 1e−6 | 265 | −0.126589596 | 0.074900104 | 0.000667942 | −0.035866224 |
| iterative | 0 | 278 | −0.125955384 | 0.074753873 | 0.000716237 | −0.036036210 |

The singles cutoff alone changes ORCA's F12 correction by 55.45 μEh
while the first two terms are unchanged. This accounts for part of the
84.14 μEh difference from the archive. A 28.68 μEh difference remains
at equal numeric thresholds. The two implementations' singles spaces
and amplitudes need not coincide. This experiment provides no basis
for attributing the residual to an ORCA error.

For the separated water control with TCutMKN = TCutPNO = 0, ORCA's
$2V$ changes from −0.245830842602 to −0.245832588577 Eh as TCutDO
changes from 0 to 0.005. The corresponding $B-X_F$ changes from
0.144784463562 to 0.144784388927 Eh. These amplitude-free terms also
help diagnose the [MP2 domain difference](M5_DLPNO_F12.md). At zero
TCutDO the MP2 benchmark matches each term within $10^{-8}$ Eh.
At 0.005 the differences are +1.18 and +0.25 μEh. The conventional
driver uses a pivoted Cholesky selection of projected atomic orbitals.
Replacing it in an isolated CPU control with spectral truncation at
$10^{-8}$ reproduced the ORCA count of 2296 PNOs (default 2316).
The F12 difference persisted at 1.33 μEh. The production driver is unchanged.

### Reproduction

To repeat the orbital-rank diagnostic in a separate CPU process, restrict
the change of orthogonalization to a single control calculation.

```python
import json
from unittest.mock import patch
import numpy as np
from benchmarks.dlpno_f12 import DATA, correct, reference, with_signed_domains
from electrolites.dlpno import setup

def spectral(s, f, cut):
    w, q = np.linalg.eigh(s)
    x = q[:, w > cut] / np.sqrt(w[w > cut])
    e, v = np.linalg.eigh(x.T @ f @ x)
    return x @ v, e

atom = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())['cases']['h2o_2_far']
basis = json.loads((DATA / 'mp2_f12_orca7.json').read_text())['basis']['D']
mf = reference(atom, basis)
for func in (setup.orthocanonicalize, spectral):
    with patch.object(setup, 'orthocanonicalize', func):
        s = with_signed_domains(mf, False, do=.005, mkn=0., pno=0.)
    f = correct(s)
    count = sum(s.X[p].shape[1] for p, (i, j) in enumerate(s.pl.pairs) if i <= j)
    print(count, f.e_2v, f.e_b - f.e_xf, f.e_f12 + .107541009854)
```

Run the regression and comparison with

```bash
python -m pytest -q tests/test_dlpno_ccsd_f12.py
python -m benchmarks.dlpno_ccsd_f12 --gpu
python -m benchmarks.dlpno_ccsd_f12_native --write "$work"
for dir in "$work"/*; do (cd "$dir" && "$orca" calc.inp > calc.out) || exit 1; done
python -m benchmarks.dlpno_ccsd_f12_native --read "$work"
```

Choose a new scratch directory for `work` and the absolute ORCA executable
path for `orca`. The two separated-water calculations are considerably
larger than the monomer controls.

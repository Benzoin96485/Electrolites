# STEOM-CCSD and IH-FSMR-CCSD excitation energies

This is the first stage of [G11](Electrolites_Next_Development_Plan.md):
canonical vertical excitation energies of closed-shell molecules (real RHF
orbitals), singlets and triplets, with exact or density-fitted integrals on
CPU and GPU. Code: [`electrolites/steom.py`](../electrolites/steom.py).

## Use

```python
from pyscf import cc, gto, scf
from electrolites import steom

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H .015 -.757 .587", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
mycc = cc.CCSD(mf, frozen=1)
mycc.conv_tol, mycc.conv_tol_normt = 1e-10, 1e-8
mycc.kernel()

model = steom.prepare(mycc, nroots=5)      # active space, IP, EA, S
print(model.ip.energies, model.ip.singles_weight, model.ip.used)
r = model.solve(5)                         # singlets, Eh
print(r.energies, r.active_character)
t = model.solve(5, triplet=True)
fs = model.solve(5, method="ih-fsmr")
print(steom.oscillator_strengths(mycc, r)) # CIS-like estimate
```

| CC object | Integrals | Device |
|---|---|---|
| `pyscf.cc.CCSD(mf)` | exact | CPU |
| `pyscf.cc.CCSD(mf).density_fit(auxbasis=...)`, or CCSD on a DF-RHF | fitted | CPU |
| `gpu4pyscf.cc.ccsd_incore.CCSD(mf)` | exact | GPU |
| `electrolites.dfccsd.DFCCSD(mf)` | fitted | GPU |

`frozen` of the CC object defines the correlated orbitals in every step,
including the CIS step.

## Equations

With $\bar H=e^{-T}He^{T}$ and a normal-ordered exponential $\lbrace e^{S}\rbrace$,

$$
G=\lbrace e^{S}\rbrace^{-1}\,\bar H\,\lbrace e^{S}\rbrace ,\qquad S=S^{IP}+S^{EA}.
$$

$S^{IP}$ replaces an active hole $m$ by inactive holes $i'$ and by $2h1p$
configurations, $S^{EA}$ does the same for active particles $e$. The condition
that $G$ no longer couples an active $1h$ ($1p$) configuration to inactive
$1h$ ($1p$) and to $2h1p$ ($2p1h$) is solved by IP- and EA-EOM-CCSD. With right
vectors $r^{\lambda}$ and $C_{m\lambda}=r^{\lambda}_m$,

$$
S_{i'}^{m}=\sum_\lambda r^{\lambda}_{i'}\,(C^{-1})_{\lambda m},\qquad
S_{ij}^{bm}=\sum_\lambda r^{\lambda,b}_{ij}\,(C^{-1})_{\lambda m}.
$$

Excitation energies are the eigenvalues of $G$ in the space of singles. Let
$P$ project on singles, $Q$ on higher excitations and
$X=P\lbrace e^{S}\rbrace P$. $\lbrace e^{S}\rbrace$ never lowers the excitation
level, so its inverse only enters through $X^{-1}$ and

$$
PGP = X^{-1}\left(\bar H_{PP}X + W\right),\qquad
W=P\bar H\,Q\lbrace e^{S}\rbrace P .
$$

This is exact for the given $T$ and $S$. $W$ needs the doubles made by
$S^{IP}$, $S^{EA}$ and their products and the triples made by
$\lbrace S^{IP}_2S^{EA}_2\rbrace$. Only $\bar F_{ov}$, $\bar W_{ooov}$,
$\bar W_{vovv}$ and the bare $(ov|ov)$ connect them to singles. The code
diagonalizes the similar matrix $\bar H_{PP}+WX^{-1}$, whose eigenvector
$C_{ia}$ is the singles part of $\lbrace e^{S}\rbrace|R\rangle$.

**IH-FSMR-CCSD.** The ORCA 7 manual (eqs. 5.95 and 5.96) defines

$$
H_I=\bar H_{PP}+P\bar H\,Y\,P_M,\qquad
Y=Q\left(S_2^{IP}+S_2^{EA}+S_2^{IP}S_1^{EA}+S_1^{IP}S_2^{EA}+S_2^{IP}S_2^{EA}\right)P_M ,
$$

where both orbitals of the model space $P_M$ are active. The manual prints one
symbol, $P_O$, for the space of $H_I$. We read it as all singles, model plus
intermediate. This gives $H_I=\bar H_{PP}+WP_M$ with the $W$ above. The two
methods coincide when all orbitals are active ($X=1$, $P_M=1$).

**Spin.** For $S$ from doublet IP and EA vectors the spin summation is closed.
With $\tilde s=2s-s^{T}$, a triplet contraction keeps $s$ where the singlet has
$s-2s^{T}$. The two contractions of $S^{IP}_2S^{EA}_2$ with one or both hole
lines on each side are the exceptions, see `_doubles_action`.

**Cost.** Dressing scales as $o^2v^3$ times the number of active orbitals,
below IP/EA-EOM itself. The singles matrix has $(ov)^2$ elements, the size of
$T_2$. It is diagonalized completely up to 1500 singles, iteratively above.

## Active space

By default `nroots` CIS singlets are averaged and the natural orbitals with a
hole or particle occupation above `othresh` / `vthresh` (0.001) become active.
`average="both"` averages the same number of singlets and triplets.
`active=(3, 2)` takes the three highest occupied and two lowest virtual
canonical MOs. A pair of matrices gives any orthonormal orbitals.

The charged roots with the largest $1h$ or $1p$ overlap with the active space
are followed. `singles_weight` is $|r_1|^2$ of the normalized vector. Roots
below `min_singles` (0.8) are excluded from $S$. The two conventions are

* `exclusion="project"` (default): the active space becomes the projection of the
  retained $r_1$ vectors on the original space. The excluded root is not needed
  otherwise and may stay unconverged.
* `exclusion="omit"`: normalize with all roots, then leave out the amplitudes
  of the excluded ones. This reproduces ORCA 7. All roots must converge.

They differ by about 0.05 mEh (STEOM) and 0.22 mEh (IH-FSMR) in water with one
excluded IP root. A retained root that does not converge raises an error. This
happens when a natural orbital spreads over several satellites. Then raise
`vthresh`, or use other active orbitals.

`active_character` is $\sum_{me}C_{me}^2/\sum_{ia}C_{ia}^2$. The ORCA manual
regards states above 98 % as converged with respect to the active space.

## Transition moments

`transition_dipoles` returns $-\sqrt2\sum_{ia}C_{ia}\langle i|\mathbf r|a\rangle$
with the right vector only, as in CIS. $T$, $\Lambda$ and $S$ do not enter the
operator. This is the simple form that the ORCA manual names for IH-FSMR and for
STEOM with `DoSimpleDens true`. It is an estimate. The ORCA default for STEOM
uses another density that is not implemented here.

## Validation

`python -m pytest tests/test_steom.py` (12 tests, 7 s on 4 threads):

| Check | Result |
|---|---|
| H₄ without symmetry, STO-3G: $\bar H$, $S$, $\lbrace e^S\rbrace$ and $G$ as 256 × 256 spin-orbital Fock-space matrices, four active spaces. All eigenvalues in the singles space against singlets plus three times the triplets, STEOM and IH-FSMR | 1.2e-12 Eh (test limit 1e-9) |
| Same matrices: $PG\lvert0\rangle=0$, active hole decoupled from inactive $1h$ and all $2h1p$ | < 1e-8 |
| All orbitals active: STEOM = IH-FSMR | < 1e-10 Eh |
| MO sign changes, rotation among active orbitals | < 1e-8 Eh |
| Water plus He at 60 Å, same active orbitals: size intensivity | < 2e-7 Eh |
| Fitted CPU path against the exact path fed with the same fitted integrals | < 1e-9 Eh |
| Iterative against full diagonalization | < 1e-9 Eh |

`tests/test_steom_gpu.py` (2 tests, one A100) compares formaldehyde, 6-31G*,
frozen core, with exact and with fitted integrals: the GPU and CPU paths agree
within 1e-11 Eh for IP, EA and both methods and spins. Call
`electrolites.patch_all()` first: GPU4PySCF's own CCSD failed in the integral
allocation of this test. No timings were measured.

**Charge transfer.** He 1s → Be 2p, 6-31G, relative to
$IP+(E_{N+1}-E_N)-1/R$, in µEh (component along the axis, perpendicular
components). Run `python -m benchmarks.steom --ct`.

| R (bohr) | STEOM-CCSD | IH-FSMR-CCSD | EOM-EE-CCSD |
|---:|---:|---:|---:|
| 20 | −597.7, 303.7 | −598.3, 303.2 | 609.9, 1505.6 |
| 50 | −39.0, 19.6 | −39.0, 19.6 | 1191.5, 1249.2 |
| 100 | −4.9, 2.5 | −4.9, 2.5 | 1225.7, 1232.9 |
| 200 | −0.6, 0.3 | −0.6, 0.3 | 1229.9, 1230.8 |

The STEOM and IH-FSMR remainders fall as $1/R^3$ with zero average, the
interaction of He⁺ with the quadrupole of Be⁻. EOM-EE-CCSD keeps an error of
1.23 mEh.

## Comparison with ORCA 7.0.0

`python -m benchmarks.steom` compares with
[stored energies](../benchmarks/data/steom_orca7.json) for water and
formaldehyde, cc-pVDZ, five roots per spin, printed to 1 µEh.

| Case | Max energy difference (µEh) | Max active % difference |
|---|---:|---:|
| STEOM singlets, six spaces, with and without frozen core | 6.5 | 0.005 |
| STEOM triplets, three spaces | 2.2 | 0.005 |
| IH-FSMR singlets, all electrons, three spaces | 4.8 | 0.005 |
| **IH-FSMR singlets, frozen core, two molecules** | **1699** | **0.09** |

Correlation energies agree within 6e-9 Eh and the IP and EA singles
percentages within 0.0011. CIS-like oscillator strengths of water agree
within 0.0012 (largest value 0.299).

* **Few µEh.** ORCA stops at DTol 1e-8 and takes no smaller value. For water in
  the (3,2) space its energies move by up to 59 µEh between DTol 1e-5 and 1e-8.
  The third root goes 0.396486, 0.396505, 0.396532, 0.396545 Eh, towards our
  0.396548. The remainder is consistent with this solver threshold. We did not
  prove it.
* **IH-FSMR with frozen core.** Freezing O 1s in water, (3,2) space, changes
  our STEOM and IH-FSMR energies by at most 0.057 and 0.062 mEh, and ORCA's
  STEOM energies by at most 0.058 mEh. Only the ORCA IH-FSMR energies change
  more, by 0.58 to 1.64 mEh. In water, dropping, doubling or changing the sign
  of any single term of $W$, or removing $S_1$, does not reproduce the ORCA
  numbers. The difference is absent in STO-3G (4 occupied and 1 virtual active),
  where both ORCA methods lie within 27 µEh of ours. The cause is not known.
* **Excluded roots.** ORCA can keep an unconverged charged root and exclude it
  later ("Faking convergence"). In water with averaged singlets and triplets it
  excludes such an EA root (0.7424 Eh, 53 % singles). The converged root is at
  0.7344 Eh with 88 % and we retain it. Energies then differ by up to 2.8 mEh.
  After excluding it here too, the largest difference is 39 µEh.
* **Skipped roots.** ORCA follows CIS guesses. For formaldehyde it reports the
  triplet at 0.384826 Eh as the fifth root and does not list the one at
  0.358550 Eh (89 % active).

## Limits

Not implemented: open shells, complex orbitals, left vectors, STEOM densities,
spin-orbit coupling, solvent, core excitation, CCSD(2) amplitudes, TDDFT-based
active spaces, COSX and local (PNO) versions. A frozen core is supported.
Not tested: molecules above the size of formaldehyde, linear dependence,
near-degenerate references and ORCA triplets for IH-FSMR. Only the lowest real
roots are returned, a complex pair among them raises an error.

## Sources

* M. Nooijen, R. J. Bartlett, J. Chem. Phys. 106, 6441 (1997),
  [10.1063/1.474000](https://doi.org/10.1063/1.474000), and 107, 6812 (1997),
  [10.1063/1.474922](https://doi.org/10.1063/1.474922). Cited as the origin of
  the method. The full texts were not available. The equations above were
  derived from the definition of $G$ in the ORCA manual and checked with the
  matrices described under Validation.
* L. Meissner, J. Chem. Phys. 108, 9227 (1998),
  [10.1063/1.476377](https://doi.org/10.1063/1.476377), intermediate
  Hamiltonian. Not read either.
* [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 5.11
  (STEOM-CCSD) and 5.12 (IH-FSMR-CCSD).
* PySCF `eom_rccsd` for the first transformation, and
  [EOM-CCSD(2)](M3_EOM_CCSD2.md) for the GPU IP and EA solvers.

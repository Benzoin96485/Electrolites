# STEOM-CCSD and IH-FSMR-CCSD excitation energies

This is the first stage of [G11](Electrolites_Next_Development_Plan.md):
canonical vertical excitation energies of closed-shell molecules (real RHF
orbitals), singlets and triplets, with exact or density-fitted integrals on
CPU and GPU, plus transition densities, state dipoles and core excitations.
Code: [`electrolites/steom.py`](../electrolites/steom.py).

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
p = steom.properties(model, r)             # singlets
print(p.oscillator, p.ground_dipole, p.state_dipoles)

full = cc.CCSD(mf).run()                   # O 1s excitations, core correlated
edge = steom.prepare(full, nroots=4, core=0)
print(edge.solve(4).energies)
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
symbol, $P_O$, for the space of $H_I$. In Meissner's article it is the space $M_0$ of all singles, model plus
intermediate, and $H_I$ is his Eq. (16). This gives $H_I=\bar H_{PP}+WP_M$ with the $W$ above. The two
methods coincide when all orbitals are active ($X=1$, $P_M=1$).

**Articles.** $G$ and $S$ are Eqs. (8)–(10) of the second article of Nooijen and Bartlett, the
conditions on $G$ are Eq. (12), and $S$ from the EOM vectors is Eqs. (28)–(30). Their
$S^{IP}$ has the opposite sign, because their operator contains one more contraction over the hole line.
They leave out $S_1$, which does not change the eigenvalues (Eqs. 31 and 32). $W$ replaces
their matrix elements, Eqs. (34)–(63). Meissner calls the energies FSCC-SD.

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

## Transition densities and dipoles

`densities` and `properties` implement the singlet densities of Ghosh et al.
(2020). $\bar E_{pq}=e^{-T}E_{pq}e^{T}$. The right states are

$$
|0\rangle,\qquad |R_k\rangle=r_0^k|0\rangle+\lbrace e^{S}\rbrace R_1^k|0\rangle ,\qquad
r_0^k=\frac{\langle 0|\bar H\lbrace e^{S}\rbrace R_1^k|0\rangle}{\omega_k},
$$

where the singles part of $\lbrace e^{S}\rbrace R_1^k$ is $C^k$ and its doubles
are $C^k$ contracted with $S_2$. The left states are

$$
\langle L_0|=\langle0|(1+\Lambda_1+\Lambda_2),\quad \Lambda\approx T^{\dagger},\qquad
\langle L_k|=\langle 0|(L_1^k+L_2^k),
$$

with $L_1^kC^l=\delta_{kl}$ and $L_2^k$ made from $L_1^k$ and $S_2$ like the
right doubles. $\Lambda_2$ and $L_2$ act on $E_{pq}C^k$ only (first order).
`l2=False` leaves both out. Then

$$
\gamma^{R}_{pq}=\langle L_0|\bar E_{pq}|R_k\rangle,\quad
\gamma^{L}_{pq}=\langle L_k|\bar E_{pq}|0\rangle,\quad
f_k=\tfrac23\,\omega_k\,\boldsymbol\mu^{R}_k\cdot\boldsymbol\mu^{L}_k ,
$$

and $\langle L_k|\bar E_{pq}|R_k\rangle$ gives the dipole of state $k$. All
densities are traceless apart from the Hartree-Fock part, so moments do not
depend on the origin. State dipoles are unrelaxed: they are not derivatives of
the STEOM energy, so finite differences do not test them.

* `left="exact"` (default) takes the left eigenvectors of the singles matrix.
* `left="inverse"` takes the generalized inverse of the computed right vectors,
  as in the article and in ORCA. The result depends on the number of roots.
  Both agree when all roots are computed. With five roots, strengths differ by
  up to 2 % in water. In formaldehyde the strongest line changes from 0.1372
  (inverse) to 0.1215 (exact) and a weak one from 0.0036 to 0.0072.

One term of $\langle L_1[\bar E,R_1]\rangle$ with $T_1$ has a minus sign in the
operator algebra and in the code. Equations 22 and 23 of the article print plus.
The further terms that the article calls STEOM-DD are not implemented.

`transition_dipoles` and `oscillator_strengths` keep the CIS-like estimate
$-\sqrt2\sum_{ia}C_{ia}\langle i|\mathbf r|a\rangle$ (`DoSimpleDens true` in ORCA).

## Core excitations

`prepare(cc, nroots, core=0)` applies the core-valence separation of
[M3_CVS](M3_CVS.md): every configuration keeps a hole in a selected core
orbital. `core` counts columns of the full MO basis. The orbitals must be
correlated. IP roots come from the projected problem, active holes are core
orbitals, active particles come from CIS states with a core hole. Because
$\lbrace e^{S}\rbrace$ replaces a core hole only by configurations that still
have one, the equations above hold unchanged in this space.

`solve(n)` diagonalizes $G$ in the singles with a core hole.
`solve(n, valence=True)` keeps the valence singles in this last step and follows
the core states. This reproduces ORCA. The two differ by 0.02 to 0.54 mEh below.
Treat one edge at a time: with O and C 1s of formaldehyde selected together, the
O 1s root lies among satellites of C 1s and did not converge. It raises an error.

## Validation

`python -m pytest tests/test_steom.py` (22 tests, about 15 s):

| Check | Result |
|---|---|
| H₄ without symmetry, STO-3G: $\bar H$, $S$, $\lbrace e^S\rbrace$ and $G$ as 256 × 256 spin-orbital Fock-space matrices, four active spaces. All eigenvalues in the singles space against singlets plus three times the triplets, STEOM and IH-FSMR | 1.2e-12 Eh (test limit 1e-9) |
| Same matrices: $PG\lvert0\rangle=0$, active hole decoupled from inactive $1h$ and all $2h1p$ | < 1e-8 |
| All orbitals active: STEOM = IH-FSMR | < 1e-10 Eh |
| Printed energies of N₂ and Ne, both methods, see below | all printed digits |
| Tied levels (Ne $2p\to3s$): as many independent vectors as roots | smallest singular value > 0.1 |
| MO sign changes, rotation among active orbitals | < 1e-8 Eh |
| Water plus He at 60 Å, same active orbitals: size intensivity | < 2e-7 Eh |
| Densities, $r_0$: every element against $\lbrace e^S\rbrace$, $e^{T}$ and $E_{pq}$ as Fock-space matrices, three active spaces, with and without the $L_2$, $\Lambda_2$ terms | < 1e-8 |
| Core-valence separation: projected Fock-space matrices, both variants of the last step, singlets and triplets | < 1e-9 Eh |
| Fitted CPU path against the exact path fed with the same fitted integrals | < 1e-9 Eh |
| Iterative against full diagonalization | < 1e-9 Eh |

**Printed energies.** With the basis, geometry and active space of the articles, all energies agree
with the printed digits (one CO value by one unit of the last digit). The table lists the printed numbers. The tables of Nooijen and Bartlett are in eV, those of Meissner in Eh.

| Case | Active holes, particles | STEOM-CCSD | IH-FSMR-CCSD |
|---|---|---|---|
| N₂, 1s frozen, four states | 4, 2 | 9.446, 10.368, 10.833, 13.981 eV | 0.3458, 0.3791, 0.3966, 0.5149 Eh |
| Ne, five states | 4, 4 | 0.5939, 0.6606, 0.6620, 0.6711, 1.6143 Eh | 0.5936, 0.6603, 0.6616, 0.6704, 1.6139 Eh |
| C₂, 1s frozen, ¹Πu and ¹Σu⁺ | 3, 9 | 1.422, 5.726 eV | 0.0514, 0.2101 Eh |
| CO, six singlets, one σ and one π active | 4, 3 | 9.33, 12.19, 11.04, 11.19, 11.20, 11.77 eV | not printed |
| CO, six singlets, two σ and two π active | 4, 6 | 8.82, 11.88, 10.33, 10.47, 11.10, 11.61 eV | not printed |

The articles do not print basis and geometry of N₂, Ne and C₂. We used cc-pVDZ, for Ne and C₂ with one
diffuse s and p function, and bond lengths of 2.068 and 2.348 bohr. The printed EOM-CCSD energies
of the same tables, which agree to all digits, confirm them. N₂ and Ne are in the tests, C₂ and CO (1.1282 Å, Sadlej basis, all electrons) were run by hand. C₂ needs `min_singles=0`, because two of
its EA roots have less than 80 % singles. The water and CH₂ tables were not repeated, because their
basis is not given and our guess for water did not reproduce EOM-CCSD.

`tests/test_steom_gpu.py` (3 tests, one A100) compares formaldehyde, 6-31G*,
frozen core, with exact and with fitted integrals: the GPU and CPU paths agree
within 1e-11 Eh for IP, EA and both methods and spins. Strengths from the densities
agree within 2e-11 and state dipoles within 7e-11 au. For the C 1s edge (exact
integrals) energies and strengths agree within 4e-12. Call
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

**Signs of the doubles.** The doubles of EOM-EE-CCSD should be close to those
made by $S$. A least-squares fit $r_2=a\,x_2(S^{IP})+b\,x_2(S^{EA})$ for four
states each of water and formaldehyde (cc-pVDZ, frozen core) gives $a$ between
0.94 and 1.10 and $b$ between 0.80 and 0.97.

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

**Densities.** ORCA default (`DoSimpleDens false`, `AddL2term true`) against
`left="inverse"`, same active spaces, five roots.

| | water (3,2) | formaldehyde (5,3), core frozen |
|---|---:|---:|
| $f$, ORCA | 0.02693, 0, 0.09630, 0.08067, 0.28197 | 0, 0.14030, 0.00191, 0.00324, 0 |
| $f$, here | 0.02692, 0, 0.09626, 0.08028, 0.28152 | 0, 0.13715, 0.00196, 0.00360, 0 |
| $f$ from left moments only, max difference | 7e-6 | 2.0e-5 |
| Ground-state dipole, max difference (au) | < 1e-6 | < 1e-6 |
| Excited-state dipoles, max difference (au) | 0.22 | 0.76 |

Left moments and ground-state dipoles, which contain no $S$, agree. The other
differences disappear when three signs are changed: the $S^{EA}_2$ part of the
doubles, both $S_2$ parts in $r_0$, and the $T_1$ term named above. With these
signs the strengths agree within 2.1e-5, $r_0$ within 1.3e-5 and the state
dipoles within 2.3e-4 au. The core excitations below follow the same pattern,
with dipoles within 1.9e-3 au. For the tied pair of HF the strengths agree within 1e-6, while
the left-only values, which depend on the choice of vectors, differ by 9e-4. The
operator matrices and the EOM-EE doubles support the signs used here, and so does Eq. (94) of
the second article of Nooijen and Bartlett with the signs of their $S$. This is
inferred from printed numbers, not from the ORCA source. `as_orca` in
`benchmarks/steom.py` contains the changed signs for the comparison only.

**Core excitations**, automatic active space, four roots, E − ORCA in µEh.

| Edge | CVS-IP | `valence=True` | default |
|---|---:|---:|---:|
| water, O 1s | −43 | −26 to −36 | −142 to −298 |
| formaldehyde, O 1s | −40 | −28 to −38 | −59 to −328 |
| formaldehyde, C 1s | −35 | −16 to −33 | −78 to −411 |
| HF, F 1s | −44 | −13 to −37 | −211 to −548 |

The remainder has the size of the difference in the core IP itself, which
[M3_CVS](M3_CVS.md) lists as unexplained for RHF. ORCA's core IP of water
converges to 19.966729 Eh between DTol 1e-7 and 1e-8, so the solver
threshold is an unlikely cause. ORCA runs with two edges at once are not reproduced.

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
  where both ORCA methods lie within 27 µEh of ours. In six further active
  spaces of water the first root differs by 0.47 to 1.01 mEh, independent of the
  number of active holes. Without $S_1^{EA}$ this falls to 0.03 to 0.32 mEh but
  does not vanish. The article decides: for N₂ with frozen core, Meissner prints
  0.3458, 0.3791, 0.3966 and 0.5149 Eh, as here. ORCA gives 9.388, 10.286, 10.762 and 13.978 eV, that is
  0.3450, 0.3780, 0.3955 and 0.5137 Eh. With all electrons it agrees with this module
  (0.001 eV). The frozen-core IH-FSMR energies of ORCA are therefore wrong by about 1 mEh. The cause is not known.
* **Excluded roots.** ORCA can keep an unconverged charged root and exclude it
  later ("Faking convergence"). In water with averaged singlets and triplets it
  excludes such an EA root (0.7424 Eh, 53 % singles). The converged root is at
  0.7344 Eh with 88 % and we retain it. Energies then differ by up to 2.8 mEh.
  After excluding it here too, the largest difference is 39 µEh.
* **Skipped roots.** ORCA follows CIS guesses. For formaldehyde it reports the
  triplet at 0.384826 Eh as the fifth root and does not list the one at
  0.358550 Eh (89 % active).

## Limits

Not implemented: open shells, complex orbitals, densities of triplets and
of IH-FSMR, STEOM-DD terms, CCSD(2) amplitudes, TDDFT-based
active spaces, COSX and local (PNO) versions. A frozen core is supported. Separate modules add
[spin-orbit coupling](M3_STEOM_SOC.md) and [a continuum solvent](M3_STEOM_PCM.md).
Not tested: molecules above the size of formaldehyde, linear dependence,
near-degenerate references and core
triplets, core IH-FSMR, and the accuracy of the strengths against other methods. Only the lowest real
roots are returned, a complex pair among them raises an error.

## Sources

* S. Ghosh et al., Mol. Phys. 118, e1818858 (2020),
  [10.1080/00268976.2020.1818858](https://doi.org/10.1080/00268976.2020.1818858),
  densities.
* M. Nooijen, R. J. Bartlett, J. Chem. Phys. 106, 6441 (1997),
  [10.1063/1.474000](https://doi.org/10.1063/1.474000), and 107, 6812 (1997),
  [10.1063/1.474922](https://doi.org/10.1063/1.474922), STEOM-CCSD. The code was derived from the
  definition of $G$ before the articles were available. Not used: the left doubles
  of Eq. (82), the triples part of the densities, Eq. (96), and doubly ionized or attached states.
* L. Meissner, J. Chem. Phys. 108, 9227 (1998),
  [10.1063/1.476377](https://doi.org/10.1063/1.476377), intermediate
  Hamiltonian, Eqs. (7)–(17).
* [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 5.11
  (STEOM-CCSD) and 5.12 (IH-FSMR-CCSD).
* PySCF `eom_rccsd` for the first transformation, and
  [EOM-CCSD(2)](M3_EOM_CCSD2.md) for the GPU IP and EA solvers.

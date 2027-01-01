# Spin configurations of ionized and electron-attached states

Use `adc_ion_configurations.analyze` on the checked IP-ADC(2),
[CVS-IP-ADC(2)](M3_ADC_CVS_IP_WINDOW.md) or EA-ADC(2) windows from
[`adc_charged.solve`](M3_ADC_CHARGED.md). It reports the weights of
one-hole (1h) or one-particle (1p) configurations and of their
2h1p or 2p1h satellites. A separate field gives the Dyson pole
strength. A state with a large shake-up contribution can have a weak
one-electron line, as in the second ionization of LiH below.

```python
from pyscf import gto, scf
from electrolites import adc_charged, adc_ion_configurations as cfg

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
ion = adc_charged.solve(mf, "ip", 2, auxbasis="cc-pvdz-ri")
for g in cfg.analyze(ion, min_amplitude=.1):
    print(g.indices, g.energies, g.main, g.satellite, g.pole_strength)
    for x in g.entries:
        print(x.family, x.channel, x.holes, x.particles, x.amplitude)
```

| LiH root | IP (Eh) | 1h weight | 2h1p weight | Spin-summed pole strength |
|---|---:|---:|---:|---:|
| 0 | 0.28868663 | 0.93750632 | 0.06249368 | 1.85201654 |
| 1 | 0.60634667 | 0.01162434 | 0.98837566 | 0.02392789 |

The second state has a dominant configuration with both holes in
orbital 1 and an alpha particle in orbital 2. These numbers use the
basis and fit distributed with PySCF. They illustrate the distinction
between two measures of state character, without a photoionization
cross-section model.

## Reading a table

- Pass distinct zero-based root indices as the second argument.
  Selecting any member returns its entire rank-checked group once,
  in order of first request. Omitting the argument selects all groups.
  For a single state each row carries a signed `amplitude`. For a
  multiplet the rows carry the diagonal of its projector, the sum of
  squared amplitudes over all members. A signed amplitude would depend
  on the basis within the group, so it is `None`.
- `holes` and `particles` contain `Orbital(spin, index)` labels.
  The indices refer to the original SCF orbitals in each spin, before
  freezing or selecting the core. `spin` gives the net electron removed
  or added. The channel names for a main line are `alpha` and `beta`.
  Satellite channels `aa`, `ab`, `ba`, `bb` give the net electron spin
  first and the spin of the additional particle-hole pair second.
- `min_amplitude` filters on the square root of each weight. A value
  of zero keeps every nonzero term. `retained` and `omitted` track the
  effect of the filter. `main`, `satellite`, `channels` and the two
  spin arrays in each of `hole_weights` and `particle_weights` use all
  configurations. For a group of size $k$, main and satellite weights
  sum to $k$. With satellite weight $w$, IP hole and particle totals
  are $(k+w,w)$. EA interchanges them. A frozen MO has zero weight.
  These marginals count labels in the ADC intermediate-state basis.
  For electron-density changes use the [charged-state populations](M3_RADC_CHARGED.md).
- The eigenproblem can use CPU or CUDA. The table is built on the
  host, using the published eigenvectors and solver checks. CPU
  analyses reapply the matrix action in the selected space. CUDA
  analyses check the convergence flags, residuals and consistency
  with the device vectors. A zero cutoff may produce a table as
  large as the whole spin configuration space.

## Spin and phase convention

Order spin orbitals alpha before beta, then by increasing original
index. Apply annihilations in the reported order, followed by
creations in reverse order. For example, $(i,j)\to a$ stands for
$a^\dagger_a a_j a_i|\Phi\rangle$, with $i<j$. Changing an MO phase
multiplies each affected coefficient by that phase for every occurrence
of the MO. The root itself has a free overall sign.

For RHF the table represents the $M_s=+1/2$ doublet member, hence
removal of beta or addition of alpha. Let $d_{rij}$ denote the stored
satellite tensor, where $r$ is the additional particle in IP or the
additional hole in EA. Write $\eta=-1$ for IP and $+1$ for EA. The
coefficient of the mixed pair $(i\alpha,j\beta)$ is $\eta d_{rij}$.
The like-spin pair with $i<j$ has coefficient
$\eta(d_{rij}-d_{rji})$. The singles keep their stored sign. The
squared norm of these spin configurations is

```math
\sum_i s_i^2+\sum_{rij}\left(2d_{rij}^2-d_{rij}d_{rji}\right).
```

This gives the restricted $2I-P$ metric of
[Banerjee and Sokolov, Eqs. (46)–(49)](https://arxiv.org/pdf/2012.06714#page=14).
The factor of two in their Eq. (50) counts both RHF partners for
`pole_strength`. The spectroscopic amplitudes also include the
[transition operator, Eqs. (15)–(18)](https://arxiv.org/pdf/2012.06714#page=3),
so doubling the 1h or 1p weight does not yield the pole strength.

For UHF each state contributes one spin channel. In the packed
PySCF order `aaa, bab, aba, bbb` the factors for converting
the four satellite blocks to the operator convention above are
$(+,+,-,+)$ in IP and $(-,+,-,-)$ in EA. Both spin columns of an
RHF-limit UHF solve are included when the group contains both
partners. The result is invariant to orthogonal mixing within an
exactly degenerate group. For a UHF reference the
[effective spin-square operator](M3_UADC_ION_SPIN.md) distinguishes
states of different total spin in the same channel.

The [CVS window](M3_ADC_CVS_IP_WINDOW.md) passes through the actual
configuration mask, including non-prefix cores and different alpha
and beta sets. Its default accepts one or two core holes, as in the
single-reference case of [de Moura and Sokolov, Fig. 2](https://arxiv.org/pdf/2112.00505#page=3).
The control over correlated core holes is independent of the control
over double-core configurations.

## Verification

```bash
python -m benchmarks.adc_ion_configurations --tiny
python -m benchmarks.adc_ion_configurations --cvs
python -m benchmarks.adc_ion_configurations --closed
python -m benchmarks.adc_ion_configurations --pyscf
python -m benchmarks.adc_ion_configurations_orca --audit
```

Append `--gpu` to the first four commands for CUDA.

1. Full matrices in a bare Slater determinant basis are assembled
   independently from AO integrals, the fluctuation potential and
   perturbative ground-state amplitudes. RHF uses the null space of
   the spin-raising operator at $M_s=+1/2$. The UHF control includes
   both spin sectors. Conventional and independently fitted ERIs for
   water and NH₂ in STO-3G give 220 valence and 324 selected-core roots
   in 526 groups. All four combinations of core correlation and
   double-core selection are exercised. One free sign per isolated
   state is shared by the main and all satellite configurations.
2. Summing over the complete spectrum gives unit weight for each UHF
   determinant. For RHF the corresponding doublet projector diagonal
   is one for a single open shell. For three open shells it is $2/3$
   since the excluded quartet has weight $1/3$ in each product state.
   Further controls rotate the LiH $\Pi$ pair, mix its four UHF
   partners, and change orbital and state phases independently.
3. Four closed-shell controls compare both UHF partner tables with the
   RHF table and its spin flip. The larger controls use PySCF on AO
   integrals reconstructed with an independent Coulomb-metric solve,
   in cc-pVDZ for water and NH₂. They compare the first three roots
   with five reference roots available in each of IP and EA. Host
   Lanczos and rootwise Davidson also pass the four larger cases.

Maximum absolute differences for the default solver follow.

| Independent control | CPU | A100 CUDA |
|---|---:|---:|
| Determinants, energy (Eh) | 5.33e−15 | 1.60e−14 |
| Determinants, signed coefficient | 2.04e−12 | 2.50e−12 |
| Determinants, orbital marginal | 1.51e−12 | 1.85e−12 |
| Full-spectrum closure | 3.56e−15 | 2.89e−15 |
| PySCF cc-pVDZ, stored vector element | 3.51e−11 | 1.64e−10 |
| PySCF cc-pVDZ, satellite weight | 1.64e−12 | 3.77e−12 |
| PySCF cc-pVDZ, pole strength | 1.66e−12 | 3.77e−12 |

### Native output boundary

[ORCA 7 §5.5.4.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
lists `IP-ADC2` and `EA-ADC2`. In two replays of the same 16 decks
with ORCA 7.0.0, every process returned status 11 with an MDCI error.
Three IP jobs stopped during the initial guess. The remaining 13
printed converged RHS tables with 52 main and 11 satellite labels.
IP used `i -> x` and EA used `x -> a`, with an extra `j -> b` for a
satellite. The [diagnostic archive](../benchmarks/data/adc_ion_configurations_orca7.json)
records dispatch, label counts and failures. It supplies no numerical
amplitudes, energies or pole strengths. The spin decomposition above
is an Electrolites convention tested against explicit determinants.

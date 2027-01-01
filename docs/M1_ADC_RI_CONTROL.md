# A controlled comparison of RI-ADC(2) singlets in ORCA 7.0.0

For the [RHF water test](M1_ADC_DF.md#orca-700-comparison), the third
ORCA excitation exceeds the Hermitian intermediate-state result by
9.5111 microhartree. **Replacing one average of two ordered products by
one of its terms predicts the shift**. This observation also holds for
eight further geometries and for exact-product helium. A test of
right-hand amplitudes distinguishes the order of multiplication.
The [configuration analysis](M3_ADC_CONFIGURATIONS.md) extends that
comparison to both single and double labels in the nine-root manual
example and eight helium basis sets.

This is evidence about numerical output. We cannot identify a specific
internal ORCA contraction, and other effective operators could give the
same results. The production solver retains the Hermitian equations.
No parameter is fitted to the observed shifts.

## Water and independent implementations

We used conventional RHF, all electrons, cc-pVDZ, the cc-pVDZ/C
correlation fit and three singlets. The geometry in Å is
`O 0 0 0; H 0 .75 .49; H 0 -.8 .52`. The ORCA MP2 reference energy
is −76.223036394446 Eh. Its difference from the CPU reconstruction
is below 7e−10 Eh.

| Root | Hermitian, Eh | ORCA, Eh | Observed shift, µEh | Predicted shift, µEh |
|---|---:|---:|---:|---:|
| 1 | 0.307087171372 | 0.307087653255 | 0.481883 | 0.480894 |
| 2 | 0.383169031405 | 0.383169101328 | 0.069923 | 0.065514 |
| 3 | 0.384963535806 | 0.384973046899 | 9.511094 | 9.510401 |

The control forms the full fitted AO tensor by solving the Coulomb
metric on the CPU. It supplies that tensor to PySCF 2.13.0 and to a
separate adcc 0.17.0 calculation. The adcc provider is local to each
calculation. Every requested MO block is transformed from the supplied
tensor because the default provider can recompute integrals from the
molecule even when `mf._eri` has been set. The independent
[GPU solver tests](M1_ADC_DF.md) use direct three-center contractions.

Across six fits (cc-pV{D,T,Q}Z/C and def2-{SVP,TZVP,QZVPP}/C), the
two CPU implementations agree within 3.9e−14 Eh and 3.1e−11 in
oscillator strength over 18 roots. The largest residual of the ordered
prediction relative to ORCA is 4.44e−9 Eh. ORCA's EOM-like transition
moments, described in [section 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2),
are outside this strength comparison.

Removing `DTol` from the tight deck changes the printed EOM threshold
from 1e−8 to 1e−5 and moves a root by 5.36e−6 Eh. Removing `STol`
alone leaves the three property values unchanged. Tightening both to
1e−13 and 1e−14 respectively still prints 1e−8. Tightening the SCF
and integral screening, rotating the molecule twice or swapping the
hydrogens changes the tight excitation energies by at most 2.22e−11 Eh.
The residuals discussed here refer to tight runs.

## Ordered product test

For the Hermitian construction see [Herbst et al., section 2](https://arxiv.org/pdf/1910.07757#page=4)
and [Rehn, section 3.4, Eqs. 3.63 and 3.70–75](https://archiv.ub.uni-heidelberg.de/volltextserver/19871/1/Dissertation_Dirk_Robert_Rehn.pdf#page=46).
In particular Eq. 3.72 contains two energy denominators with equal
weight. Define real spatial-orbital quantities in chemists' notation

$$
K_{ijab}=(ia|jb),\qquad
d_{ia}=\epsilon_a-\epsilon_i,\qquad
t_{ijab}=-K_{ijab}/(d_{ia}+d_{jb}),
$$

$$
W_{ijab}=2t_{ijab}-t_{ijba},\qquad
B_{ijab}=2K_{ijab}-K_{ijba}.
$$

The ordered products in this spin-adapted singlet calculation are

$$
O_{ij}=-\sum_{kac}W_{ikac}K_{jkac},\quad
V_{ab}=-\sum_{ikc}W_{ikac}K_{ikbc},\quad
Q_{ia,jb}=\sum_{kc}W_{ikac}B_{jkbc}.
$$

Writing $\operatorname{sym}(X)=(X+X^T)/2$, the singles block is

$$
S=S_{\rm CIS}+
\operatorname{sym}(O\otimes I_v+I_o\otimes V+Q).
$$

The independently constructed $S$ agrees with PySCF within 4e−14 Eh.
For the diagnostic we add $(Q-Q^T)/2$ **only** to $S$. This selects
the denominator on the row side. Singles–doubles coupling and the
doubles block stay fixed. We test both signs with a nonsymmetric
Davidson solve, starting from the Hermitian roots and checking residuals,
ordering and continuity of right vectors in the same coordinates.
The cosine is a numerical identification check in the packed basis.
It is distinct from a physical state overlap.

On the tight water case, moving only the occupied or virtual product
to one side leaves a maximum discrepancy of at least 6.5e−6 Eh.
Ordering both $O$ and $Q$ leaves 4.4e−7 Eh. In separate tests we
substitute unfitted AO integrals in the direct or exchange part of
$S_{\rm CIS}$, the coupling blocks, or the kernel with MP2 amplitudes
held fixed. Each leaves at least 7.7e−6 Eh. The `--blocks` command
reports every variant and the signs of its three shifts.

## Two-electron control without library ADC or integrals

For one centered He atom, assign normalized primitive s functions with
exponents $a,b,\ldots$ and one auxiliary s function for every distinct
sum $a+b$. The fit spans every orbital product. For $p=a+b$, $q=c+d$,

$$
S_{ab}=(2\sqrt{ab}/p)^{3/2},\qquad
h_{ab}=S_{ab}(3ab/p-4\sqrt{p/\pi}),\qquad
(ab|cd)=2S_{ab}S_{cd}\sqrt{pq/[\pi(p+q)]}.
$$

The reference uses only these integrals and a generalized eigenproblem.
With one doubly occupied orbital 0, let $K_{ab}=(0a|0b)$ and
$t_{ab}=-K_{ab}/(d_a+d_b)$. Then $Q=tK$ and $V=-tK$ cancel,
and $O=-E_{\rm MP2}$. Use normalized spatial singlets and unordered
virtual pairs $b\le c$. The singles block is $S_{\rm CIS}-E_{\rm MP2}I$,
doubles are diagonal with $d_b+d_c$, and the coupling is

$$
U_{a,bc}=\frac{(0b|ac)+h_{0b}\delta_{ac}
                 +(0c|ab)+h_{0c}\delta_{ab}}{\sqrt{1+\delta_{bc}}}.
$$

Here $h_{0b}=-(00|0b)$ by stationarity. For two s functions the
commutator vanishes, and all three tests agree within 1.1e−12 Eh.
For three s functions the entire singlet matrix is 5×5. Over 18 exponent
triples the largest discrepancy is 1.48e−6 Eh. Adding $(tK-Kt)/2$
in singles predicts the first root within 9.87e−10 Eh. Across all 28
completed primitive cases, the reference and MP2 correlation energies
agree within 6.76e−12 and 4.12e−13 Eh respectively.

Transposition preserves eigenvalues, so energies alone cannot determine
the sign. Four of the triples also print the first double excitation.
Compare its magnitude divided by the first single, i.e.
$\sqrt{2}|u_{11}/u_1|$ for normalized spatial configurations. This
cancels both overall normalization and orbital phases.

| Exponents | Printed ratio | Absolute error, symmetric | Ordered | Transpose |
|---|---:|---:|---:|---:|
| 2, .4, .1 | 0.20873 | 3.17e−5 | 2.47e−7 | 6.34e−5 |
| 20, 4, .1 | 0.33706 | 8.63e−6 | 4.62e−7 | 1.78e−5 |
| 4, 1, .05 | 0.36443 | 6.09e−5 | 2.74e−7 | 1.21e−4 |
| 2, .5, .125 | 0.21316 | 4.08e−5 | 5.64e−7 | 8.20e−5 |

The printed amplitudes have six decimal places. Their ratios support
the row-side choice within rounding in all four cases.

## Further geometries and the Li basis convention

Before running the following ORCA jobs we evaluated the same hypothesis
on distorted water, NH₃, NH₄⁺, formaldehyde, H₂O₂, CH₃⁻, CH₄ and LiH₂⁻.
The [input generator](../benchmarks/adc_ri_orca.py) defines each geometry,
orbital basis and charge. All have three roots and cc-pVDZ/C. After
matching the Li basis, the maximum energy discrepancy across these
24 roots is 2.453e−5 Eh for the Hermitian model and 1.871e−8 Eh
for the ordered model. For the 21 available ratios of absolute single
excitation amplitudes to the largest printed one in the same root,
the maximum errors are 0.06315, 0.0000410 and 0.13037 for the
symmetric, ordered and transposed operators respectively. These ratios
retain solver and orbital sensitivity beyond the six digits printed.
No amplitudes entered the energy predictions.

LiH₂⁻ initially disagreed already at RHF. The Li cc-pVDZ d exponent
in ORCA's `PrintBasis` is 0.1144, matching [BSE revision 1](https://github.com/MolSSI-BSE/basis_set_exchange/blob/master/basis_set_exchange/data/dunning/cc-pVDZ-base.1.json).
PySCF 2.13.0 uses 0.1239 as in [revision 0](https://github.com/MolSSI-BSE/basis_set_exchange/blob/master/basis_set_exchange/data/dunning/bse_v0/cc-pVDZ.0.json).
Both were checked in [BSE 0.12](https://pypi.org/project/basis-set-exchange/0.12/).
Expanding Li orbital contractions in the input shifts the ORCA
reference from −8.4363765591 to −8.4357473594 Eh. Expanding only the
auxiliary basis leaves all three roots unchanged to 1e−10 Eh.
With either matched orbital basis the maximum error of the ordered
energy prediction is below 1.08e−8 Eh. The original Li prediction used
the older exponent. The explicit-basis reruns are follow-up controls.

## Completion and reproduction

The [compact archive](../benchmarks/data/adc_ri_orca7.json) covers 104
runs including the 12 initial probes. The reader verifies each input
digest, and checks the echoed deck, program, sector, convergence, root
order, termination and property tables when reading raw outputs.
ORCA's eV field divided by 27.2113834 agrees with `FinalEnergy` minus
`groundTotalEnergy` for root 1 to 6.7e−15 Eh across 75 completed runs.
This conversion factor is specific to these output records.

- All eight charged runs printed three converged roots and exited with
  status 11 in MDCI. They are excluded from numerical validation.
- All 18 three-s-function cases with `NRoots 2` plus three solver
  controls ended with a BLAS dimension error in MDCI and **exit status
  zero**. No energies from these runs are used. For exponents 5, 1,
  .25, `DoRootwise true` completes. Its roots at 1.433894 and 7.076913 Eh
  match the first and third singlets. The intervening root has only
  1.18% singles weight. Simply pairing by energy rank would be misleading.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.adc_ri_orca --audit
python -m benchmarks.adc_ri_control --helium
python -m benchmarks.adc_ri_control --water --adcc
python -m benchmarks.adc_ri_control --holdout --adcc
python -m benchmarks.adc_ri_control --blocks
python -m pytest -q tests/test_adc_ri_control.py
```

Omit `--adcc` to skip the independent adcc solve. To regenerate the
archive run `python -m benchmarks.adc_ri_orca --run NEW_DIR --orca /absolute/path/to/orca --save new.json`.
An existing directory can be checked with `--read DIR`. The audit tests
the recorded 7.0.0 behavior, including the failure modes. A change in
those outcomes calls for review of the evidence.

# Dipole energy of distant pairs in DLPNO

Pairs of localized orbitals that fail both the overlap test (`T_CUT_DO_IJ`)
and the dipole test (`T_CUT_PRE`) are not correlated explicitly. Their MP2
energy is estimated from transition dipoles. Up to this fix every such pair
was counted twice.

## Closed shells

At long range exchange vanishes, and an unordered pair $i<j$ has four spin
cases, each with the energy $-\sum_{ab} V_{ab}^2/\Delta_{ab}$. Hence

$$E_{ij} = -\frac{4}{R_{ij}^6}\sum_{ab}
\frac{[\mathbf d_{ia}\cdot\mathbf d_{jb}
-3(\hat{\mathbf R}\cdot\mathbf d_{ia})(\hat{\mathbf R}\cdot\mathbf d_{jb})]^2}
{\varepsilon_a+\varepsilon_b-f_{ii}-f_{jj}}, \qquad
E_{\rm dipole} = \sum_{i<j} E_{ij}.$$

`dip_e[i, j]` already held this complete pair energy, in both triangles, and
the whole matrix was summed. The tree code used a factor of two to reproduce
that sum. The same doubling was in the fragment ledger.

Now each unordered pair enters once in the energy (dense and hierarchical),
in both gradient codes and in the fragment, LED and HFLD tables. The
thresholds and the selection of distant pairs did not change.

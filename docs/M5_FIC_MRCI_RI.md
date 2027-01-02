# Common-fit FIC-MRCI, DDCI3, CEPA(0), ACPF and AQCC

The `density_fit=mc.with_df` option of
[`fic_mrci` and `fic_ddci3`](../electrolites/fic_mrci.py) uses the CAS
reference fit for Coulomb, exchange and every two-electron matrix element.
It changes the integrals in the [stationary energy](M5_FIC_MRCI.md#definition).
The retained excitation classes, metric cutoff and root selection follow
the same rules as for exact integrals. [DDCI3](M5_FIC_DDCI3.md) omits
the IJAB sector before projection.

```python
from pyscf import gto, mcscf, scf
from electrolites.fic_mrci import fic_mrci, fic_ddci3

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
mc = mcscf.CASCI(mf, 2, 2).run()
assert mf.converged and mc.converged

opts = dict(density_fit=mc.with_df, nfrozen=1, conv_tol=1.e-9, backend='cpu')
r = fic_mrci(mc, 'mrci', **opts)
d = fic_ddci3(mc, **opts)
assert r.converged and d.converged
print(r.e_tot, r.e_tot + r.e_davidson, d.e_tot)
print(d.make_rdm1(ao_repr=True))
```

Use `'cepa0'`, `'acpf'` or `'aqcc'` as the method in `fic_mrci` to change
the energy functional. The Davidson correction is separate and only
defined for `'mrci'`. The density from `make_rdm1` is the derivative of
the total functional before the correction, with fixed orbitals and CAS
coefficients. For two-body and raw integral derivatives or CASCI response,
see [FIC integral derivatives](M5_FIC_MRCI_RESPONSE.md).
Both entry points require the actual fit object of a fitted
PySCF CASCI or CASSCF, with a co-moving atom-centred full-range auxiliary
basis and fitting of both J and K. Omitting the option requires exact
integrals throughout.

The fit reconstructs dense four-index MO integrals in memory. The CPU
builds the fitted integrals and active strings. `backend='gpu'` moves
the external-space contractions to CuPy. The
[active-space size and convergence limits](M5_FIC_MRCI.md#limits)
still apply.

## Independent determinant comparison

Run `python -m benchmarks.fic_mrci_ri`. The options `--case water` and
`--gpu` restrict the input or compare device contractions against the host
[benchmark](../benchmarks/fic_mrci_ri.py). The benchmark reconstructs
the raw three-centre matrix $B$ and auxiliary metric $V$ and forms
$B^\mathsf{T} V^+ B$ in the original MO basis. At reduced rank it retains
the leading metric eigenspace of the prescribed dimension. Frozen
electrons remain explicitly occupied in the full determinant vectors.
An SVD of the spin-free excitations acting on the reference selects
the independent directions in each class at $\sigma^2 > 10^{-6}$.

In the resulting orthonormal basis with the reference first, the control
diagonalizes the full projected Hamiltonian directly,

$$
(H-H_{00} I)y=E_c\,\mathrm{diag}(1,\lambda I)y,\qquad y=(1,x)^T.
$$

For CEPA(0) the lower block gives a linear equation for $x$. In all
five cases the stationary functional gives the spin-summed derivative

$$
D=\frac{\langle\Psi|E|\Psi\rangle
 -(1-\lambda)\lVert x\rVert^2 D_0}{1+\lambda\lVert x\rVert^2}.
$$

Here $\Psi$ is the unnormalized determinant vector with coefficients
$y$ in the contracted basis and $D_0$ is the reference density. A
separate check adds a symmetric AO one-body perturbation to $H$ and
resolves the projected system at four field strengths, $\pm10^{-4}$
and $\pm2\times10^{-4}$. Richardson extrapolation gives a slope to
compare with the AO contraction of `make_rdm1`.

The table gives maximum absolute errors over five methods per case
on CPU with STO-3G and Weigend fitting, `conv_tol=1.e-9`. Energies
are in Eh, density errors are the largest element in the AO basis
and slope errors refer to the seeded operator in the benchmark.

| Reference | Frozen | Reference energy | Correlation energy | AO density | Field slope |
|---|---:|---:|---:|---:|---:|
| BeH₂ CASCI(2,2) | 1 | 1.78e−15 | 4.45e−16 | 3.94e−10 | 8.37e−11 |
| BeH₂ CASSCF(2,2) | 0 | 3.56e−15 | 5.76e−16 | 2.32e−10 | 1.13e−10 |
| CH₂ triplet CASCI(4,4) | 1 | 4.27e−14 | 6.54e−15 | 6.22e−11 | 7.04e−11 |
| NH₂ doublet CASSCF(3,3) | 1 | 7.11e−14 | 7.71e−16 | 2.08e−10 | 5.33e−11 |
| H₂O second singlet CASCI(4,3) | 1 | 4.27e−14 | 6.32e−15 | 3.10e−10 | 2.34e−10 |

All retained class dimensions matched. The maximum absolute error in
`c0` was 1.18e−11. The MRCI Davidson correction agreed to 4.63e−13 Eh.
On A100, the tests compared MRCI for H₂O, DDCI3 for BeH₂ and AQCC for
NH₂ to the same determinant control within 1.e−9 Eh in both energies
and 1.e−8 for the densities and field slopes.

The [tests](../tests/test_fic_mrci_ri.py) include a
rank-70 fit with 71 auxiliaries, a two-electron comparison to fitted
FCI in 6-31G, a full-CAS limit, and invalid mixed fits. These comparisons
test the chosen fitted Hamiltonian. They do not measure the fit error
relative to exact integrals or establish an ORCA fitting convention.

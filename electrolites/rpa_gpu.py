"""Direct RPA correlation energy on the GPU (`docs/FEATURE_TARGETS_PYSCF_2.13.md`
P8).

PySCF's ``gw.rpa.RPA`` (dRPA on a mean-field reference, 40-point scaled
Gauss-Legendre imaginary-frequency grid) runs on the host and re-reads the
(ov|P) tensor from HDF5 at every frequency; GPU4PySCF has no RPA.  Here the
same energy expression,

    E_c = sum_w  w_k / 2pi  [ ln det(1 - Pi(iw)) + tr Pi(iw) ],
    Pi_PQ(iw) = sum_ia B^P_ia chi0_ia(w) B^Q_ia,
    chi0 = 2 f e / (w^2 + e^2)   (e = e_i - e_a, f = f_i - f_a),

with the fitted B from GPU4PySCF's bdiv integrals (as PySCF's
DFMP2-derived class: the SCF's own auxiliary basis on a density-fitted
reference, else mp2fit) resident on the device: per frequency one SYRK
(1 - Pi = 1 + X^T X, X = |chi0|^1/2 B, positive definite) and a Cholesky
log-determinant.  E_hf is the exact-exchange (HF) energy of the reference
orbitals with the same fitting, as PySCF's ``get_e_hf``.

The implementation is ``electrolites.rpa``, which also has unrestricted
references, densities and gradients. This class keeps PySCF's convention
of an exact-exchange energy fitted in the auxiliary basis of E_c.

    rpa = electrolites.rpa_gpu.RPA(gpu_mf).run()
    rpa.e_corr, rpa.e_tot
"""
from .rpa import RPA as _RPA


class RPA(_RPA):
    """dRPA on a GPU4PySCF RHF/RKS or UHF/UKS reference."""

    def __init__(self, mf, frozen=None, auxbasis=None, **kwargs):
        kwargs.setdefault('exx', 'fit')
        super().__init__(mf, frozen, auxbasis, **kwargs)

"""Double-hybrid DFT energies and gradients on the GPU
(`docs/FEATURE_TARGETS_PYSCF_2.13.md` P4).

Neither PySCF 2.13 nor GPU4PySCF 1.8.1 has double hybrids: ``B2PLYP`` is a
``KeyError`` in libxc's name table (the wheel's libxc is built without its
double-hybrid entries), and the manual recipe -- a hybrid RKS plus a scaled
MP2 on its orbitals -- has no gradient anywhere (PySCF's ``grad/mp2.py`` on a
KS reference is not a double-hybrid gradient: its Z-vector uses the HF
response).  Here:

* the energy is a GPU RKS (UKS for open shells) with the functional's DFT
  part, then GPU4PySCF's DF-MP2 (DF-UMP2) on its orbitals, scaled per spin
  component: E = E_KS + c_os E_os + c_ss E_ss;
* the gradient is ``electrolites.dfmp2_grad`` on that RKS/UKS. It has the
  KS response (fxc and the scaled exact exchange) in the Z-vector, the XC
  skeleton derivative contracted with the relaxed density, and the scaled
  amplitudes throughout. LDA, GGA and meta-GGA DFT parts, global or
  range-separated exact exchange, DF or exact SCF
  (`docs/M2_DH_MGGA_RSH_GRAD.md`).

A range-separated DFT part written as an xc string (wB2PLYP's
``0.47*ITYH + 0.53*HF + 0.47*LR_HF(0.3), 0.73*LYP``) needs
``electrolites.xc_omega``: GPU4PySCF's device libxc otherwise keeps the
short-range exchange functional at libxc's default omega.
``DoubleHybrid`` applies it.

    from electrolites.dhdft import DoubleHybrid
    dh = DoubleHybrid(mol, 'B2PLYP').run()
    g = dh.Gradients().kernel()

``PARAMETERS`` lists the built-in functionals (DFT part as a PySCF xc string,
c_os, c_ss); any other is ``DoubleHybrid(mol, (xc, c_os, c_ss))``. Names
follow ORCA's keywords. Every entry except PBE-QIDH reproduces ORCA 6.1.1's
energy (`tests/test_dhdft_mgga_rsh.py`; the range-separated ones to 2.3e-6
Eh in the KS part, from ORCA's own short-range B88 and PBE exchange). No entry includes a
dispersion correction: the DSD/revDSD entries are the parameter sets
fitted without one.
"""
import numpy as np
import cupy as cp

from pyscf import lib
from pyscf.lib import logger

PARAMETERS = {
    # Grimme, J. Chem. Phys. 124, 034108 (2006)
    'B2PLYP': ('0.53*HF + 0.47*B88, 0.73*LYP', .27, .27),
    # Karton et al., J. Phys. Chem. A 112, 12868 (2008)
    'B2GPPLYP': ('0.65*HF + 0.35*B88, 0.64*LYP', .36, .36),
    # Schwabe and Grimme, Phys. Chem. Chem. Phys. 8, 4398 (2006)
    'MPW2PLYP': ('0.55*HF + 0.45*GGA_X_MPW91, 0.75*LYP', .25, .25),
    # Bremond and Adamo, J. Chem. Phys. 135, 024106 (2011)
    'PBE0-DH': ('0.5*HF + 0.5*PBE, 0.875*PBE', .125, .125),
    # Bremond et al., J. Chem. Phys. 141, 031101 (2014): a_x = 3^(-1/3),
    # c = 1/3 exactly; ORCA rounds them to 0.69 and 0.33
    'PBE-QIDH': ('0.693361*HF + 0.306639*PBE, 0.666667*PBE',
                 .333333, .333333),
    # Tarnopolsky et al., J. Phys. Chem. A 112, 3 (2008)
    'B2K-PLYP': ('0.72*HF + 0.28*B88, 0.58*LYP', .42, .42),
    'B2T-PLYP': ('0.60*HF + 0.40*B88, 0.69*LYP', .31, .31),
    # ORCA 6.1.1's parameters (manual Table 3.12)
    'B2NC-PLYP': ('0.81*HF + 0.19*B88, 0.45*LYP', .55, .55),
    # Chai and Mao, Chem. Phys. Lett. 538, 121 (2012): a_x = 2^(-1/3);
    # ORCA rounds it to 0.7937
    'PBE0-2': ('0.793701*HF + 0.206299*PBE, 0.5*PBE', .5, .5),
    # Kozuch and Martin, J. Comput. Chem. 34, 2327 (2013), without
    # dispersion. P86 on VWN5, as ORCA (libxc GGA_C_P86VWN)
    'DSD-BLYP/2013': ('0.75*HF + 0.25*B88, 0.53*LYP', .46, .60),
    'DSD-PBEP86/2013': ('0.72*HF + 0.28*PBE, 0.44*GGA_C_P86VWN', .51, .36),
    'DSD-PBEB95': ('0.70*HF + 0.30*PBE, 0.52*MGGA_C_BC95', .48, .22),
    # ORCA's /2021 parameter set (manual Table 3.12); its -D4 variant
    # shares these parameters
    'REVDSD-PBEP86/2021': ('0.69*HF + 0.31*PBE, 0.4224*GGA_C_P86VWN',
                           .5935, .0566),
    # r2SCAN double hybrids (SOS1: c_os = 4/3 c_MP2, c_ss = 0), ORCA
    # 6.1.1's parameters (manual Table 3.12), including its 0.3076 exchange of the 69 % entries (the
    # HF and DFT exchange then sum to 1.001)
    'R2SCAN-CIDH': ('0.55*HF + 0.45*MGGA_X_R2SCAN, 0.8333*MGGA_C_R2SCAN',
                    .1667 * 1.333, 0.),
    'R2SCAN-QIDH': ('0.6934*HF + 0.3076*MGGA_X_R2SCAN, '
                    '0.6667*MGGA_C_R2SCAN', .3333 * 1.333, 0.),
    'R2SCAN0-2': ('0.7937*HF + 0.2063*MGGA_X_R2SCAN, 0.5*MGGA_C_R2SCAN',
                  .5 * 1.333, 0.),
    'R2SCAN0-DH': ('0.5*HF + 0.5*MGGA_X_R2SCAN, 0.875*MGGA_C_R2SCAN',
                   .125 * 1.333, 0.),
    'PR2SCAN50': ('0.5*HF + 0.5*MGGA_X_R2SCAN, 0.75*MGGA_C_R2SCAN',
                  .25 * 1.333, 0.),
    'PR2SCAN69': ('0.6934*HF + 0.3076*MGGA_X_R2SCAN, 0.5556*MGGA_C_R2SCAN',
                  .4444 * 1.333, 0.),
    # range-separated: short-range B88 or PBE exchange in the
    # Iikura-Tsuneda-Yanai-Hirao form (libxc ITYH, ITYH_PBE), full
    # long-range HF exchange.
    # Casanova-Paez, Dardis and Goerigk, JCTC 15, 4735 (2019), with
    # ORCA's parameters
    'WB2PLYP': ('0.47*ITYH + 0.53*HF + 0.47*LR_HF(0.3), 0.73*LYP',
                .27, .27),
    'WB2GP-PLYP': ('0.35*ITYH + 0.65*HF + 0.35*LR_HF(0.27), 0.64*LYP',
                   .36, .36),
    'WB88PP86': ('0.35*ITYH + 0.65*HF + 0.35*LR_HF(0.2), '
                 '0.58*GGA_C_P86VWN', .42, .42),
    'WPBEPP86': ('0.30*GGA_X_ITYH_PBE + 0.70*HF + 0.30*LR_HF(0.18), '
                 '0.68*GGA_C_P86VWN', .48, .48),
    # Bremond et al., JCTC 14, 4052 (2018); J. Chem. Phys. 150, 201102
    # (2019)
    'RSX-QIDH': ('0.31*GGA_X_ITYH_PBE + 0.69*HF + 0.31*LR_HF(0.27), '
                 '0.67*PBE', .33, .33),
    'RSX-0DH': ('0.5*GGA_X_ITYH_PBE + 0.5*HF + 0.5*LR_HF(0.33), 0.875*PBE',
                .125, .125),
}


class DoubleHybrid(lib.StreamObject):
    """A double-hybrid calculation with these attributes:

    - ``_scf``: the GPU RKS, or the UKS when ``unrestricted`` (default: when
      ``mol.spin != 0``);
    - ``mp``: the GPU DF-MP2 or DF-UMP2 on its orbitals;
    - ``e_tot`` and ``e_corr`` (the scaled MP2 part)."""

    def __init__(self, mol, xc='B2PLYP', density_fit=True, auxbasis=None,
                 ri_auxbasis=None, frozen=None, unrestricted=None):
        from gpu4pyscf import dft
        from electrolites import xc_omega
        xc_omega.apply()
        if isinstance(xc, str):
            key = xc.upper().replace('-', '').replace('_', '')
            table = {k.replace('-', ''): v for k, v in PARAMETERS.items()}
            if key not in table:
                raise KeyError(f'unknown double hybrid {xc!r}; give '
                               '(xc, c_os, c_ss)')
            xc_dft, self.c_os, self.c_ss = table[key]
            self.name = xc
        else:
            xc_dft, self.c_os, self.c_ss = xc
            self.name = xc_dft
        self.mol = mol
        self.verbose = mol.verbose
        self.stdout = mol.stdout
        if unrestricted is None:
            unrestricted = mol.spin != 0
        self.unrestricted = bool(unrestricted)
        mf = (dft.UKS if self.unrestricted else dft.RKS)(mol, xc=xc_dft)
        if density_fit:
            mf = mf.density_fit(auxbasis=auxbasis)
        self._scf = mf
        self.ri_auxbasis = ri_auxbasis
        self.frozen = frozen
        self.mp = None
        self.e_corr = None

    def kernel(self):
        from gpu4pyscf.mp import dfmp2, dfump2
        mf = self._scf
        if mf.mo_coeff is None or not mf.converged:
            mf.kernel()
        cls = dfump2.DFUMP2 if self.unrestricted else dfmp2.DFMP2
        mp = cls(mf, frozen=self.frozen, auxbasis=self.ri_auxbasis)
        mp.ps, mp.pt = self.c_os, self.c_ss
        mp.kernel()
        self.mp = mp
        self.e_corr = (self.c_os * float(mp.e_corr_os)
                       + self.c_ss * float(mp.e_corr_ss))
        logger.note(self, '%s: E_KS = %.12f  E_corr(scaled) = %.12f  '
                    'E = %.12f', self.name, mf.e_tot, self.e_corr,
                    self.e_tot)
        return self.e_tot

    @property
    def e_tot(self):
        return float(self._scf.e_tot) + self.e_corr

    def Gradients(self):
        from electrolites.dfmp2_grad import Gradients
        if self.mp is None:
            self.kernel()
        return Gradients(self.mp)

    nuc_grad_method = Gradients

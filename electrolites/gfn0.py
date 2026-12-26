"""Native, non-self-consistent GFN0-xTB. See docs/M6_GFN0.md."""
from functools import cached_property

import numpy as np
import torch

from . import gfn0_data
from ._gfn_basis import Basis
from ._gfn0_model import Model0
from ._gfn_model import _sum_by
from .gfn import _density, _fermi, _thermal
from .xtb import _molecule, _positive

# Keep the xTB 6.8.0 convention also for partially occupied degenerate levels.
_KB = 3.166808578545117e-6


def _numpy(t):
    return t.detach().cpu().numpy().copy()


class GFN0:
    """GFN0-xTB for a molecular PySCF geometry in double precision.

    This is one common Hamiltonian with separate alpha and beta electron
    counts. No SCF cycles or spin polarization are involved. At the
    default 300 K, e_tot includes the electronic entropy. The reported
    charges and dipole use EEQ, not the Mulliken populations of the
    tight-binding eigenvectors. All results use atomic units.
    """
    gfn = 0
    spin_polarized = False

    def __init__(self, mol, *, device='cpu', temperature=300.):
        self.mol = mol
        self.device = torch.device(device)
        self.temperature = temperature
        self.converged = False
        self.e_tot = None
        self._setup()

    def _setup(self):
        if self.gfn != 0 or self.spin_polarized is not False:
            raise ValueError('GFN0 requires a common Hamiltonian')
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('GFN0 supports CPU and CUDA')
        self._kt = _KB*_positive('temperature', self.temperature)
        self.z, self.xyz, self.charge, self.spin = _molecule(self.mol)
        self._params = gfn0_data._parameters(gfn0_data.archive_path())
        self.basis = Basis(self.z, self.xyz, self.charge, self.spin, self._params[0])
        self.nelec = self.basis.nelec
        self.__dict__.pop('_model', None)

    def _build(self, deriv=False):
        return Model0(self.basis, self.z, self.xyz, self._params, self.device, deriv=deriv)

    @cached_property
    def _model(self):
        return self._build()

    def _configuration(self):
        return self.gfn, self.spin_polarized, self.temperature, self.device

    def _check(self):
        if not self.converged:
            raise RuntimeError('run GFN0 first')
        z, xyz, q, spin = _molecule(self.mol)
        if (not np.array_equal(z, self.z) or not np.array_equal(xyz, self.xyz)
                or q != self.charge or spin != self.spin or self._options != self._configuration()):
            raise RuntimeError('molecule or settings changed, rerun GFN0')

    def get_ovlp(self):
        return _numpy(self._model.s)

    def get_hcore(self):
        return _numpy(self._model.h)

    def get_fock(self):
        self._check()
        return self.get_hcore()

    def kernel(self):
        """Solve the two charge problems and diagonalize H0 once."""
        self.e_tot = None
        self.converged = False
        self._setup()
        m = self._model
        s, u = torch.linalg.eigh(m.s)
        if float(s[0]) < 1.e-8:
            raise ValueError('GFN0 overlap is nearly singular')
        x = u*s.rsqrt()
        eps, c = torch.linalg.eigh(x.T@m.h@x)
        c = x@c
        self.mo_energy = _numpy(eps)
        self.mo_coeff = _numpy(c)
        f = np.stack([_fermi(self.mo_energy, n, self._kt) for n in self.nelec])
        self.occupations = f
        self.mo_occ = f.sum(0)
        occ = m.value(f)
        self._spin_dm = _density(c, occ)
        self._dm = self._spin_dm.sum(0)
        self._weighted = _density(c, eps*occ.sum(0))
        self.components = {k: float(v) for k, v in m.energy(self._dm).items()}
        self.components['entropy'] = _thermal(f, self._kt)
        self.e_tot = sum(self.components.values())
        if not np.isfinite(self.e_tot):
            raise RuntimeError('nonfinite native GFN0 energy')
        self.cn = _numpy(m.cn)
        self.charges = _numpy(m.q)
        self.dispersion_charges = _numpy(m.d4_q)
        pop = _sum_by((self._spin_dm*m.s).sum(2).T, m.ao, m.n)
        core = np.bincount(self.basis.atom, weights=self.basis.refs)
        self.mulliken_charges = core-_numpy(pop.sum(1))
        self.spins = _numpy(pop[:, 0]-pop[:, 1])
        self._options = self._configuration()
        self.converged = True
        return self.e_tot

    def run(self):
        self.kernel()
        return self

    def make_rdm1(self, *, spin_resolved=False):
        self._check()
        return _numpy(self._spin_dm if spin_resolved else self._dm)

    def dipole(self):
        """EEQ dipole about the Cartesian origin, in e Bohr."""
        self._check()
        return self.charges@self.xyz

    def gradient(self):
        """Analytic free-energy derivative, including both EEQ responses."""
        self._check()
        with torch.enable_grad():
            return self._build(deriv=True).gradient(self._dm, self._weighted)

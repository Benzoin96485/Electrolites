"""Skala 1.1 molecular KS energies, analytic nuclear gradients and linear response.

PySCF performs the SCF and AO evaluation. The functional, feature contractions
and their derivatives run on the requested PyTorch device. The original
Microsoft CPU and CUDA TorchScript checkpoints are separate. See docs/M6_SKALA.md.
"""
from numbers import Integral

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.grad import rhf as rhf_grad, uhf as uhf_grad

from . import _skala
from ._scalar_ecp import ScalarECPGrad


def _validate(mol):
    if getattr(mol, 'dimension', 0) or mol.symmetry or mol.cart:
        raise ValueError('Skala requires a nonperiodic, nonsymmetry-adapted spherical basis')
    if (not mol.natm or mol.nao_nr() == 0 or getattr(mol, '_pseudo', {})
            or np.any(mol.atom_charges() <= 0)):
        raise ValueError('Skala requires real atoms without ghosts or pseudopotentials')
    # Skala 1.1 covers H-Xe in training. Its model inputs do not include
    # nuclear charges or a core-density term. Limit core replacement to
    # the def2 family checked with the published model and native driver.
    for i in np.unique(mol._ecpbas[:, gto.ATOM_OF]):
        symbol = mol.atom_pure_symbol(i)
        ecp = mol._ecp.get(mol.atom_symbol(i), mol._ecp.get(symbol))
        if (not 37 <= gto.charge(symbol) <= 54 or mol.atom_nelec_core(i) != 28
                or ecp != gto.basis.load_ecp('def2-svp', symbol)):
            raise ValueError('Skala accepts only scalar def2-ECP with 28 core electrons for Rb-Xe')
    if not np.isfinite(mol.atom_coords()).all():
        raise ValueError('non-finite nuclear coordinates')


def _d3(mol, grad):
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    # The checked 1.1 checkpoints specify b3lyp5. Two-body BJ, no ATM.
    return DFTD3Dispersion(mol, 'b3lyp5', version='d3bj', atm=False).get_dispersion(grad=grad)


class _KS:
    _keys = {'device', 'block_size', 'with_d3'}

    def __init__(self, mol, checkpoint, *, device, level, block_size, with_d3):
        _validate(mol)
        if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
            raise ValueError('block_size must be a positive integer')
        if not isinstance(level, Integral) or isinstance(level, bool) or not 0 <= level <= 9:
            raise ValueError('choose a PySCF grid level between 0 and 9')
        if not isinstance(with_d3, bool):
            raise ValueError('with_d3 must be True or False')
        super().__init__(mol, xc='Skala-1.1')
        self._model, self.device = _skala.load(checkpoint, device)
        self.block_size, self.with_d3 = int(block_size), with_d3
        if len(mol._ecpbas):
            # Avoid a loss of electron count in older MINAO projections
            # onto ECP orbitals. Explicit user guesses remain available.
            self.init_guess = 'atom'
        self.small_rho_cutoff = 0
        self.grids.level = int(level)
        self.grids.alignment = 1
        # Neural-network intermediates have mixed precision.
        self.conv_tol = 1.e-8
        self.conv_tol_grad = 1.e-6

    def dump_flags(self, verbose=None):
        scf.hf.SCF.dump_flags(self, verbose)
        lib.logger.info(self, 'Skala 1.1 on %s, D3(BJ) = %s', self.device, self.with_d3)
        self.grids.dump_flags(verbose)
        return self

    def reset(self, mol=None):
        if mol is not None:
            _validate(mol)
            if mol.spin and isinstance(self, dft.rks.RKS):
                raise ValueError('cannot reuse a restricted Skala object for nonzero spin')
            # PySCF keeps the previous orbitals for a scanner's initial guess.
            # They are not a stationary solution at the next geometry.
            self.converged = False
        return super().reset(mol)

    def do_nlc(self):
        return False

    def do_disp(self, disp=None):
        if disp is not None or self.disp is not None:
            raise ValueError('use with_d3 to control Skala dispersion')
        return self.with_d3

    def get_dispersion(self):
        return float(np.asarray(_d3(self.mol, False)['energy']).item()) if self.with_d3 else 0.

    def initialize_grids(self, mol=None, dm=None):
        if mol is not None and mol is not self.mol:
            raise ValueError('call reset(mol) before evaluating a different geometry')
        if self.grids.coords is None:
            self.grids.build(self.mol, sort_grids=False)
        return self

    def _check_grid(self):
        if self.xc != 'Skala-1.1' or self.nlc or self.small_rho_cutoff != 0:
            raise ValueError('Skala requires its original functional and complete atom grids')
        self.initialize_grids()

    def xc_energy(self, dm, *, nuclear=False):
        """Return E_xc and V_xc, or E_xc and explicit dE_xc/dR at fixed AO density."""
        if not isinstance(nuclear, bool):
            raise ValueError('nuclear must be True or False')
        self._check_grid()
        return _skala.evaluate(self._model, self.device, self.mol, self.grids,
                               dm, self.block_size, nuclear=nuclear)

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        if hermi != 1:
            raise NotImplementedError('Skala supports only real Hermitian ground-state densities')
        if dm is None:
            dm = self.make_rdm1()
        dm = np.asarray(dm)
        if isinstance(self, dft.uks.UKS) and dm.ndim == 2:
            dm = np.stack((dm, dm)) * .5
        if isinstance(self, dft.rks.RKS) and dm.ndim != 2:
            raise ValueError('restricted Skala expects a single density matrix')
        self.initialize_grids(mol)
        exc, vxc = self.xc_energy(dm)
        total = dm if dm.ndim == 2 else dm.sum(axis=0)
        j = self.get_j(self.mol, total)
        ej = .5 * np.einsum('ij,ji', j, total)
        return lib.tag_array(vxc+j, ecoul=ej, exc=exc, vj=j, vk=None)

    def nuc_grad_method(self):
        return _UGradient(self) if isinstance(self, dft.uks.UKS) else _RGradient(self)

    Gradients = nuc_grad_method

    def xc_response(self, dm, dm1):
        """Return the induced AO XC potential at a fixed density, without J."""
        from .skala_response import xc_response
        return xc_response(self, dm, dm1)

    def polarizability(self, freq=0., *, tol=1.e-7, max_cycle=80):
        """Dipole response (a.u.) at real or imaginary frequency, plus diagnostics."""
        from .skala_response import polarizability
        return polarizability(self, freq, tol=tol, max_cycle=max_cycle)

    def hyperpolarizability(self, *, return_info=False, tol=1.e-7, max_cycle=80):
        """Static first hyperpolarizability beta[i,j,k] in a.u. with optional diagnostics."""
        from .skala_cubic import cubic
        result = cubic(self, tol, max_cycle, moving=False)
        return result if return_info else result['hyperpolarizability']

    def raman_derivative(self, *, return_info=False, tol=1.e-7, max_cycle=80):
        """Static d(alpha)/dR in bohr², indexed by atom, direction and two fields."""
        from .skala_cubic import cubic
        result = cubic(self, tol, max_cycle, moving=True)
        return result if return_info else result['derivative']

    def raman(self, hessian=None, *, mass=None, laser_nm=None, temperature=298.15,
              tol=1.e-7, max_cycle=80):
        """Analytic harmonic Raman activities (Å⁴/amu) and optional relative Stokes weights."""
        from .skala_cubic import raman
        return raman(self, hessian, mass, laser_nm, temperature, tol, max_cycle)

    def TDA(self):
        """Adiabatic TDA on the current RKS or UKS solution."""
        from ._skala_td import RTDA, UTDA
        if not self.converged:
            raise RuntimeError('a converged Skala SCF is required for TDA')
        return (UTDA if isinstance(self, dft.uks.UKS) else RTDA)(self)

    def TDDFT(self):
        """Adiabatic full Casida equations on an RKS or UKS solution."""
        from ._skala_td import RCasida, UCasida
        if not self.converged:
            raise RuntimeError('a converged Skala SCF is required for TDDFT')
        return (UCasida if isinstance(self, dft.uks.UKS) else RCasida)(self)

    CasidaTDDFT = TDDFTNoHybrid = TDDFT

    def dTDA(self, *args, **kwargs):
        raise NotImplementedError('Skala excitations require the full XC kernel')

    dRPA = dTDA

    def Hessian(self, *, tol=1.e-7, max_cycle=80):
        """Analytic Cartesian Hessian and atomic polar tensor."""
        from .skala_hessian import Hessian
        return Hessian(self, tol=tol, max_cycle=max_cycle)

    def ir(self, *, mass=None, tol=1.e-7, max_cycle=80):
        """Harmonic frequencies in cm^-1 and IR intensities in km/mol."""
        return self.Hessian(tol=tol, max_cycle=max_cycle).ir(mass=mass)

    def density_fit(self, *args, **kwargs):
        raise NotImplementedError('Skala currently uses exact Coulomb integrals')

    def to_gpu(self, *args, **kwargs):
        raise NotImplementedError('select device="cuda" and a CUDA checkpoint at construction')


class _RKS(_KS, dft.rks.RKS):
    def gen_response(self, mo_coeff=None, mo_occ=None, singlet=None, hermi=0,
                     max_memory=None, with_nlc=True):
        """Real AO potential response, charge (default) or spin (singlet=False)."""
        from .skala_response import gen_response
        return gen_response(self, mo_coeff, mo_occ, singlet=singlet, hermi=hermi,
                            max_memory=max_memory)


class _UKS(_KS, dft.uks.UKS):
    def gen_response(self, mo_coeff=None, mo_occ=None, with_j=True, hermi=0,
                     max_memory=None, with_nlc=True):
        """Real spin-resolved AO potential response with optional Coulomb term."""
        from .skala_response import gen_response
        return gen_response(self, mo_coeff, mo_occ, with_j=with_j, hermi=hermi,
                            max_memory=max_memory)


class _Grad(ScalarECPGrad):
    def kernel(self, *args, **kwargs):
        if self.mol is not self.base.mol or not self.base.converged:
            raise RuntimeError('a converged Skala SCF is required for the nuclear gradient')
        return super().kernel(*args, **kwargs)

    grad = kernel

    def get_veff(self, mol=None, dm=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.base.make_rdm1()
        if mol is not self.base.mol:
            raise ValueError('reset the mean field before evaluating a new geometry')
        self._explicit = self.base.xc_energy(dm, nuclear=True)[1]
        # PySCF contracts the derivative of J, overlap and core Hamiltonian.
        # The XC derivative already includes all AO and grid terms exactly once.
        if dm.ndim == 2:
            return self.get_j(mol, dm)
        j = self.get_j(mol, dm.sum(0))
        return np.stack((j, j))

    def extra_force(self, atom_id, envs):
        return self._explicit[atom_id]

    def get_dispersion(self):
        gradient = _d3(self.mol, True)['gradient']
        return gradient if self.atmlst is None else gradient[list(self.atmlst)]


class _RGradient(_Grad, rhf_grad.Gradients):
    pass


class _UGradient(_Grad, uhf_grad.Gradients):
    pass


def ks(mol, checkpoint, *, device='cpu', level=3, with_d3=True, unrestricted=None, block_size=4096):
    """Build a Skala 1.1 PySCF mean field using a verified local checkpoint.

    The default is RKS for spin zero, UKS otherwise. device='cuda' offloads
    the XC calculation. block_size bounds AO work arrays, leaving the neural
    model's nonlocal receptive field intact. D3(BJ) is included by default.
    Rb-Xe may use explicit 28-electron scalar def2-ECPs. See M6_SKALA_ECP.md.
    """
    if unrestricted is None:
        unrestricted = bool(mol.spin)
    if not isinstance(unrestricted, bool) or (mol.spin and not unrestricted):
        raise ValueError('nonzero spin needs unrestricted=True')
    cls = _UKS if unrestricted else _RKS
    return cls(mol, checkpoint, device=device, level=level, block_size=block_size, with_d3=with_d3)

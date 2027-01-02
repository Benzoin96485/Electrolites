"""Skala nuclear Hessian, atomic polar tensors and harmonic IR intensities.

The XC, one-electron, Coulomb, overlap, nuclear and optional pairwise D3(BJ)
terms are analytic.  One set of coupled orbital derivatives supplies both
the energy curvature and the dipole derivative.
"""
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from pyscf import gto, lib
from pyscf.data import nist
from pyscf.hessian import rhf, uhf

from ._nuclear_response import _nuclear, _origin
from ._polar_response import _orbitals
from ._scalar_ecp import ScalarECPHess
from ._skala_moving_grid import explicit_xc
from .skala_response import _reference


def _dispersion(mol):
    """Differentiate the two-body BJ energy including coordination-dependent C6."""
    import torch
    from .skala import _d3

    if mol.natm == 1:
        return np.zeros((1, 1, 3, 3))
    try:
        import tad_dftd3 as d3
    except ImportError as exc:
        raise ImportError('Skala D3 Hessian requires tad-dftd3>=0.6.0') from exc
    xyz = mol.atom_coords()
    lengths = np.linalg.norm(xyz[:, None]-xyz, axis=-1)
    # The simple-dftd3 library in pyscf-dispersion uses 40 and 60 bohr
    # cutoffs for coordination and pair dispersion, respectively.
    if any(np.min(abs(lengths-r)) < 1.e-7 for r in (40., 60.)):
        raise ValueError('D3(BJ) is not differentiable at a real-space cutoff')
    # Dispersion uses the physical element. Nuclear dipoles below use the
    # effective charge of each explicitly represented core instead.
    numbers = torch.tensor([gto.charge(s) for s in mol.elements], dtype=torch.long, device='cpu')
    if int(numbers.max()) > 103:
        raise NotImplementedError('tad-dftd3 requires Z <= 103')
    with torch.enable_grad():
        r = torch.tensor(xyz, requires_grad=True, device='cpu')
        cn = d3.ncoord.coordination_number(numbers, r, cutoff=40.,
                                           counting_function=d3.ncoord.exp_count)
        ref = d3.reference.Reference(dtype=r.dtype, device=r.device)
        weights = d3.model.weight_references(numbers, cn, ref)
        c6 = d3.model.atomic_c6(numbers, weights, ref)
        # Skala 1.1 specifies b3lyp5 and disables ATM.
        params = dict(a1=.3981, s8=1.9889, a2=4.4211, s6=1., s9=0.)
        bj = {key: r.new_tensor(value) for key, value in params.items()}
        energy = d3.disp.dispersion(numbers, r, bj, c6, cutoff=r.new_tensor(60.)).sum()
        grad, = torch.autograd.grad(energy, r, create_graph=True)
        original = _d3(mol, True)
        if (not np.allclose(float(energy.detach()), original['energy'], rtol=1.e-8, atol=1.e-11)
                or not np.allclose(grad.detach().numpy(), original['gradient'],
                                   rtol=1.e-7, atol=1.e-10)):
            raise RuntimeError('D3(BJ) energy or gradient differs from the Skala SCF implementation')
        rows = [torch.autograd.grad(g, r, retain_graph=True)[0] for g in grad.ravel()]
    return torch.stack(rows).reshape(mol.natm, 3, mol.natm, 3).transpose(1, 2).numpy()


def _core_j(mf, dm):
    """Fixed-density derivative of the core Hamiltonian and Coulomb matrix."""
    mol = mf.mol
    core = mf.nuc_grad_method().hcore_generator(mol)
    total = dm if dm.ndim == 2 else dm.sum(0)
    return _j_deriv(mol, total) + np.stack([core(i) for i in range(mol.natm)])


def _j_deriv(mol, total):
    """Fixed-density nuclear derivative of J for a symmetric AO argument."""
    deriv = []
    for lo, hi, p, q in mol.aoslice_by_atom():
        inside, outside = rhf._get_jk(
            mol, 'int2e_ip1', 3, 's2kl', ['ji->s2kl', -total[:, p:q], 'lk->s1ij', -total],
            shls_slice=(lo, hi) + (0, mol.nbas)*3)
        inside[:, p:q] += outside
        deriv.append(inside + inside.swapaxes(-1, -2))
    return np.stack(deriv)


def _fixed_dipole(mol, dm):
    """Nuclear plus explicit AO moment derivative, at the fixed lab origin."""
    apt = mol.atom_charges()[:, None, None]*np.eye(3)
    irp = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    total = dm if dm.ndim == 2 else dm.sum(0)
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        # irp differentiates the ket with respect to the electron position.
        apt[atom] += 2*np.einsum('yxij,ij->xy', irp[:, :, :, p:q], total[:, p:q])
    return apt


class _Nuclear(NamedTuple):
    co: list
    energies: list
    dc: list
    de: list
    fac: float
    core_j: np.ndarray
    h1: np.ndarray
    s1: np.ndarray
    residual: float


def _solve_nuclear(mf, dm, vxc1, tol, max_cycle):
    """Occupied orbital and Lagrange multiplier derivatives for moving nuclei."""
    mol = mf.mol
    orbitals = _orbitals(mf, np)
    co, _, gaps, restricted, fac = orbitals
    coeff = np.asarray(mf.mo_coeff)
    energy = np.asarray(mf.mo_energy)
    occ = np.asarray(mf.mo_occ)
    if restricted:
        coeff, energy, occ = coeff[None], energy[None], occ[None]
        vxc1 = vxc1[None]
    else:
        vxc1 = np.moveaxis(vxc1, 2, 0)
    if not np.isfinite(energy).all() or any(np.any(g <= 1.e-7) for g in gaps):
        raise ValueError('Skala Hessian requires a finite occupied-virtual gap above 1.e-7 Eh')
    ei = [e[w > 0] for e, w in zip(energy, occ)]
    ds = -mol.intor('int1e_ipovlp', comp=3)
    core_j = _core_j(mf, dm)
    h1 = vxc1 + core_j
    dc, de, residual = _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, np, tol, max_cycle)

    s1 = np.zeros_like(h1[0])
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        s1[atom, :, p:q] = ds[:, p:q]
        s1[atom, :, :, p:q] += ds[:, p:q].swapaxes(-1, -2)
    return _Nuclear(co, ei, dc, de, fac, core_j, h1, s1, residual)


def _relax(mol, dm, solution):
    """Form both triangles with the full energy-weighted density derivative."""
    co, ei, dc, de, fac, _, h1, s1, _ = solution
    apt = _fixed_dipole(mol, dm)
    r = mol.intor_symmetric('int1e_r', comp=3)
    relax = np.zeros((mol.natm, mol.natm, 3, 3))
    for o, e, c1, e1, f1 in zip(co, ei, dc, de, h1):
        dp = (2*fac)*(c1 @ o.T)
        dw = fac*((2*c1*e + o @ e1) @ o.T)
        relax += np.einsum('axij,byij->abxy', f1, dp)
        relax -= np.einsum('axij,byij->abxy', s1, dw)
        apt -= np.einsum('yij,axij->axy', r, dp)
    return relax, apt


def _calculate(mf, dm, tol, max_cycle):
    mol = mf.mol
    disp = _dispersion(mol) if mf.do_disp() else np.zeros((mol.natm, mol.natm, 3, 3))
    _, xc, mixed = explicit_xc(mf, dm)
    if mol.natm == 1:
        # Pure translation. No occupied-virtual rotation is determined or
        # needed, even for a degenerate atomic multiplet.
        if np.max(abs(mixed)) > 1.e-6:
            raise RuntimeError('atomic Skala potential is not translation invariant')
        return xc+disp, _fixed_dipole(mol, dm), xc, disp, None
    ref = rhf if dm.ndim == 2 else uhf
    driver = ref.Hessian(mf)
    if len(mol._ecpbas):
        driver = lib.set_class(driver, (ScalarECPHess, type(driver)))
    core, j, _ = ref._partial_hess_ejk(driver, max_memory=mf.max_memory, with_k=False)
    solution = _solve_nuclear(mf, dm, mixed, tol, max_cycle)
    relax, apt = _relax(mol, dm, solution)
    h = core + j + xc + relax + driver.hess_nuc(mol) + disp
    return h, apt, xc, disp, solution


class Hessian:
    """Full Cartesian Hessian and dipole derivative at a Skala stationary density."""

    def __init__(self, mf, *, tol=1.e-7, max_cycle=80):
        if (not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0
                or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
            raise ValueError('use a positive tolerance and iteration limit')
        self._dm = _reference(mf)
        self.base, self.mol = mf, mf.mol
        self.tol, self.max_cycle = tol, max_cycle
        self._coords = mf.mol.atom_coords()
        self._d3, self._model = mf.with_d3, mf._model
        self._points = mf.grids.coords.copy()
        self._weights = mf.grids.weights.copy()
        self._energy = np.array(mf.mo_energy)
        self._coeff = np.array(mf.mo_coeff)
        self._occupations = np.array(mf.mo_occ)
        self.de = None

    def _check(self):
        mf = self.base
        dm = _reference(mf)
        if (mf.mol is not self.mol or not np.array_equal(mf.mol.atom_coords(), self._coords)
                or mf._model is not self._model or self._d3 != mf.with_d3
                or not np.array_equal(mf.grids.coords, self._points)
                or not np.array_equal(mf.grids.weights, self._weights)
                or not np.array_equal(mf.mo_energy, self._energy)
                or not np.array_equal(mf.mo_coeff, self._coeff)
                or not np.array_equal(mf.mo_occ, self._occupations)
                or not np.allclose(dm, self._dm, atol=1.e-12, rtol=0)):
            raise RuntimeError('stale Skala Hessian after a change of reference')
        if (hasattr(mf, 'field_components')
                or getattr(mf.get_hcore, '__func__', None) is not type(mf).get_hcore):
            raise NotImplementedError('Skala Hessian requires an unperturbed core Hamiltonian')
        mf._check_grid()
        return dm

    def kernel(self):
        """Return the Hessian in (atom, atom, direction, direction) order, Eh/bohr²."""
        return self._kernel()[0]

    def _kernel(self):
        """Expose the same nuclear response for an accompanying Raman spectrum."""
        dm = self._check()
        self.de = None
        with _origin(self.mol):
            h, apt, xc, disp, solution = _calculate(self.base, dm, self.tol, self.max_cycle)
        if not np.isfinite(h).all() or not np.isfinite(apt).all():
            raise FloatingPointError('non-finite Skala Hessian or dipole derivative')
        ht = h.transpose(1, 0, 3, 2)
        self.reciprocity_error = float(np.max(abs(h-ht)))
        self.translation_error = float(np.max(abs(h.sum(0))))
        self.charge_error = float(np.max(abs(apt.sum(0)-self.mol.charge*np.eye(3))))
        if max(self.reciprocity_error, self.translation_error, self.charge_error) > 2.e-5:
            raise RuntimeError(f'Skala Hessian failed consistency checks '
                               f'(reciprocity {self.reciprocity_error:.3g}, '
                               f'translation {self.translation_error:.3g}, '
                               f'charge {self.charge_error:.3g})')
        self.hess_xc, self.hess_disp = xc, disp
        self.response_residual = 0. if solution is None else solution.residual
        self.dipole_derivative = apt
        self.de = .5*(h+ht)
        return self.de, solution

    def ir(self, *, mass=None):
        """Project the stored Hessian and dipole derivative, or solve once if needed."""
        self._check()
        if self.mol.natm < 2:
            raise ValueError('IR spectra require at least two atoms')
        if self.de is None:
            self.kernel()
        result = _project(self.mol, self.de, self.dipole_derivative, mass)
        result.update(response_residual=self.response_residual,
                      reciprocity_error=self.reciprocity_error,
                      translation_error=self.translation_error, charge_error=self.charge_error)
        return result


def _modes(mol, hessian, mass):
    """Return the same mass-normalized modes for infrared and Raman spectra."""
    from ._harmonic_modes import _normal_modes
    from .vibrations import _inputs

    h, mass, skew = _inputs(mol, hessian, mass)
    # SVD of the rigid-body space handles rotated linear molecules
    # even when the smallest principal moment rounds below zero.
    matrix = h.transpose(0, 2, 1, 3).reshape(3*len(mass), -1)
    omega, basis = _normal_modes(mol.atom_coords(), mass, matrix)
    freq = omega*nist.HARTREE2WAVENUMBER
    modes = basis.reshape(-1, len(mass), 3)/np.sqrt(mass[:, None])
    return freq, modes, h, skew


def _project(mol, hessian, apt, mass):
    """Project the Cartesian result onto mass-normalized vibrational modes."""
    freq, modes, h, _ = _modes(mol, hessian, mass)
    polar = np.einsum('max,axy->my', modes, apt)
    scale = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)
    return dict(frequency=freq, modes=modes, polar=polar,
                ir_intensity=scale*np.einsum('my,my->m', polar, polar),
                hessian=h, dipole_derivative=apt)

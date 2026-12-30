"""Spin-free X2C with a transformed Coulomb interaction in the 1e projector.

Use build for packed integrals, solve for RHF/UHF, and the result's
dipole, efg and hfc methods for first derivatives of the same energy.
See docs/M6_X2C_COULOMB.md for the precise approximation.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import gto, lib, scf

from . import _x2c_eri as eri
from . import scalar_rel
from ._population import host, real_array
from ._x2c_gradient import Gradient, gradient as _gradient

__all__ = ['build', 'solve', 'Integrals', 'Result', 'Derivative', 'Gradient']


def _boolean(x, name):
    if not isinstance(x, (bool, np.bool_)):
        raise TypeError(f'{name} must be boolean')
    return bool(x)


def _positive(x, name):
    if (not isinstance(x, Real) or isinstance(x, bool)
            or not np.isfinite(x) or x <= 0.):
        raise ValueError(f'{name} must be finite and positive')
    return float(x)


def _vector(x, name):
    v = real_array(np, host(x), name)
    if v.shape != (3,):
        raise ValueError(f'{name} requires three components')
    return v.copy()


class _Contracted(scalar_rel.ScalarHelper):
    def get_xmol(self, mol=None):
        m = self.mol if mol is None else mol
        return m, np.eye(m.nao)


class _Maps:
    """L multiplies chi and S multiplies grad(chi), including 1/p."""
    def __init__(self, helper):
        self.helper = helper
        self.xp = xp = helper.xp
        self.xmol, self.contr, tr, _ = helper._build()
        self.tr = tr
        p = xp.sqrt(2.*tr.t)
        self.p = p
        self.back = tr.binv @ self.contr
        ss = tr.w/p[:, None]/p - xp.eye(len(p))*(2.*tr.c**2)
        self.dec = d = scalar_rel._X2CProjection(xp, tr.v, xp.diag(tr.c*p), ss)
        if not float(d.e[len(p)] - d.e[len(p)-1]) > 0.:
            raise ValueError('no gap between the positive and negative energy branches')
        self.large = tr.b @ d.r @ self.back
        self.small = (tr.b/p) @ (d.x @ d.r) @ self.back
        # Avoid losing digits in a round trip through a steep primitive basis.
        if tr.full:
            self.large = self.contr + tr.b @ (d.r-xp.eye(len(p))) @ self.back
        s = xp.asarray(self.xmol.intor_symmetric('int1e_ovlp'))
        t = xp.asarray(self.xmol.intor_symmetric('int1e_kin'))
        norm = self.large.T @ s @ self.large + self.small.T @ (2*t) @ self.small
        self.overlap = xp.asarray(helper.mol.intor_symmetric('int1e_ovlp'))
        self.norm_error = float(xp.max(xp.abs(norm-self.overlap)))
        if not self.norm_error < 1.e-7:
            raise ValueError('the X2C projector loses contracted AO norm')

    def derivatives(self, *, v=None, w=None, odd=None):
        """Project electric LL/SS or spin LS fields and differentiate both maps."""
        b, p, c = self.tr.b, self.p, self.tr.c
        if odd is None:
            ll = b.T @ v @ b
            ss = (b/p).T @ w @ (b/p)
            ls = None
        else:
            ll = ss = None
            ls = b.T @ odd @ (b*(2*c/p))
        x, r = self.dec._response(ll, ls, ss)
        large1 = b @ r.d @ self.back
        small1 = (b/p) @ (x @ r).d @ self.back
        h1 = self.back.T @ self.dec._project(x, r, ll, ls, ss).d @ self.back
        return h1, large1, small1


@dataclass(frozen=True)
class Derivative:
    """Contributions from the one- and two-electron Hamiltonian derivatives."""
    one: np.ndarray
    two: np.ndarray

    @property
    def total(self):
        return self.one + self.two


class _MolecularSystem:
    """Guard the geometry, field and real-nucleus observable selections."""
    def _signature(self):
        return ((self.mol.charge, self.mol.spin, self.field.tobytes(), self.origin.tobytes())
                + tuple((m.cart, m.omega, m._atm.tobytes(), m._bas.tobytes(),
                         m._env[gto.PTR_ENV_START:].tobytes()) for m in (self.mol, self.xmol)))

    def _check(self):
        if self._built != self._signature():
            raise ValueError('molecule or fields changed, rebuild X2C Coulomb integrals')

    def _atoms(self, atoms):
        if atoms is None:
            return np.flatnonzero(self.mol.atom_charges()).tolist()
        indices = list(atoms)
        if not all(isinstance(k, Integral) and not isinstance(k, bool) and
                   0 <= k < self.mol.natm and self.mol.atom_charge(k) > 0.
                   for k in indices):
            raise ValueError('expected the index of a real nucleus')
        return list(map(int, indices))


class Integrals(_MolecularSystem):
    """Transformed AO integrals on the requested array backend.

    eri[pair(i,j), pair(k,l)] uses lower triangle order. large and small
    map each contracted orbital to primitive values and gradients.
    The small map already includes its kinetic normalization.
    """
    def __init__(self, maps, field, origin, block_size, max_memory):
        self._maps = maps
        self.mol, self.xmol = maps.helper.mol, maps.xmol
        self.backend = 'cpu' if maps.xp is np else 'gpu'
        self.large, self.small, self.overlap = maps.large, maps.small, maps.overlap
        self.norm_error = maps.norm_error
        self.hcore = maps.helper.get_hcore()
        self.field, self.origin = field, origin
        field.flags.writeable = origin.flags.writeable = False
        self._built = self._signature()
        self.eri, self._half, self.workspace_mb, self.blocks = eri.transform(
            self.xmol, self.large, self.small, block_size, max_memory)
        self.block_size, self.max_memory = block_size, float(max_memory)
        self._exchange = eri._exchange(self.eri, self.mol.nao)

    def _density(self, dm):
        self._check()
        xp = self._maps.xp
        d = real_array(xp, dm, 'AO density')
        n = self.mol.nao
        if (d.shape[-2:] != (n, n) or not d.size or not bool(xp.allclose(
                d, d.swapaxes(-1, -2), atol=1.e-9, rtol=1.e-10))):
            raise ValueError('expected real symmetric AO density matrices')
        return d

    def get_jk(self, dm):
        """Return J and K for each real symmetric density in an AO batch."""
        return eri.jk(self.eri, self._exchange, self._density(dm))

    def _spins(self, dm):
        d = self._density(dm)
        if d.ndim == 2:
            return self._maps.xp.stack((d, d))*.5
        if d.ndim != 3 or len(d) != 2:
            raise ValueError('provide a restricted density or two spin densities')
        return d

    def energy(self, dm):
        """Electronic one- and two-electron HF energies at fixed density, in Eh."""
        xp = self._maps.xp
        d = self._spins(dm)
        j, k = self.get_jk(d)
        one = xp.sum(self.hcore*d.sum(axis=0))
        two = .5*xp.sum(d*(j.sum(axis=0)-k))
        return float(one), float(two)

    def _adjoint(self, d, spin):
        return eri.adjoint(self.large, self.small, self._half, d, spin)

    def _differentiate(self, d, adjoint, **operators):
        xp = self._maps.xp
        one, large, small = self._maps.derivatives(**operators)
        direct = xp.einsum('xij,ij->x', one, d)
        response = (xp.einsum('xij,ij->x', large, adjoint[0])
                    + xp.einsum('xij,ij->x', small, adjoint[1]))
        return Derivative(host(direct), host(response))

    def electric(self, dm, v, w):
        """Electronic HF energy slopes for a batch of scalar potentials.

        v and w hold <chi|v|chi> and <grad chi|v|grad chi> over xmol.
        Include both branch response and renormalization at fixed density.
        At a stationary SCF solution this is the first energy derivative.
        """
        xp = self._maps.xp
        v, w = (real_array(xp, x, 'electric operator') for x in (v, w))
        if (v.ndim != 3 or not len(v) or v.shape != w.shape
                or v.shape[1:] != (self.xmol.nao,)*2 or not all(
                    bool(xp.allclose(a, a.swapaxes(1, 2), atol=1.e-9, rtol=1.e-9))
                    for a in (v, w))):
            raise ValueError('use matching batches of symmetric operators over xmol')
        d = self._spins(dm)
        return self._differentiate(d.sum(axis=0), self._adjoint(d, False), v=v, w=w)

    def dipole(self, dm, origin=None):
        """Total dipole in e bohr at the given origin. one includes nuclei."""
        origin = self.origin if origin is None else _vector(origin, 'origin')
        v, w = self._maps.helper.dipole_operator(origin)
        derivative = self.electric(dm, v, w)
        nuclear = self.mol.atom_charges() @ (self.mol.atom_coords() - origin)
        return Derivative(nuclear - derivative.one, -derivative.two)

    def efg(self, dm, atoms=None, *, quad_moments=None):
        """EFG (au) and contact density (bohr^-3) including map derivatives.

        V_el_one and V_el_two contain the electronic EFG contributions.
        rho_one and rho_two contain the contact contributions. Use the
        same nuclear and isotope conventions as efg_hfc.efg.
        """
        from .efg_hfc import _efg_records
        atoms = self._atoms(atoms)
        d = self._spins(dm)
        charge, adj = d.sum(axis=0), self._adjoint(d, False)
        xp = self._maps.xp
        slopes = []
        for k in atoms:
            v, w = self._maps.helper.field_gradient_operator(k)
            h = self._differentiate(charge, adj, v=xp.asarray(v), w=xp.asarray(w))
            slopes.append((h.one.reshape(3, 3), h.two.reshape(3, 3)))
        values = [one+two for one, two in slopes]
        log = lib.logger.new_logger(self.mol)
        out = _efg_records(self.mol, atoms, values, quad_moments, log)
        for site, terms in zip(out, slopes, strict=True):
            for part, m in zip(('one', 'two'), terms, strict=True):
                site['rho_'+part] = -np.trace(m)/(4*np.pi)
                site['V_el_'+part] = np.eye(3)*np.trace(m)/3. - m
        return out

    def hfc(self, dm, atoms=None, *, magnetization='charge', g_factors=None):
        """Spin hyperfine tensor in MHz, including the Coulomb map response.

        Use alpha and beta densities for the specified positive mol.spin.
        A_one and A_two are evaluated at the same spin density. Neither
        includes spin-orbit response or two-electron magnetic interactions.
        """
        from .efg_hfc import _hyperfine_site
        from .magnetic_pc import _Magnetic
        d = self._density(dm)
        if self.mol.spin <= 0 or d.ndim != 3 or len(d) != 2:
            raise ValueError('spin HFC requires positive mol.spin and two spin densities')
        spin = d[0] - d[1]
        number = host(self._maps.xp.einsum('sij,ij->s', d, self.overlap))
        if not np.allclose(number, self.mol.nelec, atol=1.e-6, rtol=0.):
            raise ValueError('spin densities disagree with molecular electron counts')
        op = _Magnetic(self._maps.helper, 2)
        adj = self._adjoint(d, True)
        result = []
        for k in self._atoms(atoms):
            f, rho, zeta = op._field(k, magnetization, spin)
            odd = f.reshape(9, self.xmol.nao, self.xmol.nao)
            h = self._differentiate(spin, adj, odd=odd)
            isotope, g, factor = _hyperfine_site(self.mol, k, g_factors)
            if not np.isfinite(factor):
                raise ValueError('expected a finite nuclear g factor')
            a = factor*h.total.reshape(3, 3)
            iso = np.trace(a)/3.
            dip = .5*(a+a.T) - np.eye(3)*iso
            result.append(dict(atom=int(k), symbol=self.mol.atom_pure_symbol(k),
                               isotope=isotope, g_N=g, A=a, A_iso=iso, A_dip=dip,
                               A_one=factor*h.one.reshape(3, 3),
                               A_two=factor*h.two.reshape(3, 3),
                               A_antisym=.5*(a-a.T), principal_dip=np.linalg.eigvalsh(dip),
                               rho_spin=float(rho), magnetization_zeta=zeta))
        return result


def build(mol, *, uncontract=True, light_speed=None, gpu=False, block_size=None,
          max_memory=None, field=(0., 0., 0.), origin=(0., 0., 0.)):
    """Transform the full spin-free Coulomb interaction with the 1e X2C maps.

    uncontract=True uses the same primitive space as scalar_rel. field
    is a uniform electric field in au. block_size limits primitive AO
    shells in the first index. max_memory is a workspace budget in MB.
    GPU mode uses libcint for primitive AO slabs and device contractions.
    """
    helper, field, origin = _helper(mol, uncontract, light_speed, gpu, field, origin)
    return Integrals(_Maps(helper), field, origin, block_size,
                     mol.max_memory if max_memory is None else max_memory)


def _helper(mol, uncontract, light_speed, gpu, field, origin):
    if not isinstance(mol, gto.Mole) or not mol._built or mol.nao < 1:
        raise TypeError('build a molecular basis first')
    if mol.omega or mol.has_ecp() or getattr(mol, '_pseudo', None):
        raise NotImplementedError('use an all-electron molecule and the full Coulomb interaction')
    scalar_rel._check_mol(mol)
    if light_speed is not None:
        light_speed = _positive(light_speed, 'light_speed')
    if _boolean(gpu, 'gpu'):
        import cupy as xp
    else:
        xp = np
    cls = scalar_rel.ScalarHelper if _boolean(uncontract, 'uncontract') else _Contracted
    helper = cls(mol.copy(), method='x2c', light_speed=light_speed, xp=xp)
    field, origin = _vector(field, 'field'), _vector(origin, 'origin')
    if np.any(field):
        helper.external = tuple(np.einsum('x,xij->ij', field, a)
                                for a in helper.dipole_operator(origin))
    return helper, field, origin


class _ProjectedHF:
    """Private adapter. Outside the kernel use only the returned Result."""
    __name_mixin__ = 'CoulombX2C'

    def get_hcore(self, mol=None):
        return self.integrals.hcore

    def get_ovlp(self, mol=None):
        return self.integrals.overlap

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        j, k = self.integrals.get_jk(dm)
        return j - .5*k if dm.ndim == 2 else j.sum(axis=0) - k

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        # A projected J/K contraction has no backend-specific .ecoul tag.
        xp = self.integrals._maps.xp
        e1 = float(xp.sum(dm*h1e))
        e2 = .5*float(xp.sum(dm*vhf))
        return e1 + e2, e2


@dataclass(frozen=True, repr=False)
class Result:
    """Converged spin-free X2C Coulomb mean field. Energies in hartree."""
    integrals: Integrals
    unrestricted: bool
    e_tot: float
    e_one: float
    e_two: float
    e_nuclear: float
    mo_energy: object
    mo_coeff: object
    mo_occ: object
    density: object
    residual: float
    cycles: int
    newton_steps: int

    @property
    def backend(self):
        return self.integrals.backend

    def gradient(self, atoms=None, *, components=False):
        """Stationary SCF gradient in Eh/bohr, also in a uniform field.

        Select distinct atom indices in the desired order, including
        ghost centers. components=True returns a Gradient with separate
        core, explicit ERI, map, metric and nuclear derivatives.
        """
        return _gradient(self, atoms, components)

    def dipole(self, origin=None):
        """Total dipole (e bohr), including changes of the two-electron map."""
        return self.integrals.dipole(self.density, origin)

    def efg(self, atoms=None, *, quad_moments=None):
        """Electric field gradients and contact densities with both terms."""
        return self.integrals.efg(self.density, atoms, quad_moments=quad_moments)

    def hfc(self, atoms=None, *, magnetization='charge', g_factors=None):
        """FC and spin-dipole hyperfine tensors (MHz) for open-shell UHF."""
        return self.integrals.hfc(self.density, atoms, magnetization=magnetization,
                                  g_factors=g_factors)


def solve(system, *, unrestricted=None, dm0=None, conv_tol=1.e-11, conv_tol_grad=None,
          max_cycle=100, newton_cycles=0, **options):
    """SCF with the transformed two-electron integrals at every iteration.

    system is a molecule or the result of build(). A molecule takes
    additional build keywords. Use UHF for nonzero spin. A user guess
    must carry two spin densities for UHF and a single density for RHF.
    The positive-energy subspace is defined by the one-electron problem
    and is held fixed during the SCF. The mean-field Fock matrix and
    total energy include the entire projected scalar interaction.
    newton_cycles permits extra local Newton steps after nonconverged
    DIIS with a small occupied-virtual gradient (below 1.e-3).
    """
    if isinstance(system, Integrals):
        if options:
            raise ValueError('build options cannot change a precomputed integral object')
        ints = system
    else:
        ints = build(system, **options)
    ints._check()
    mol = ints.mol
    xp = ints._maps.xp
    uhf = bool(mol.spin) if unrestricted is None else _boolean(unrestricted, 'unrestricted')
    if mol.spin and not uhf:
        raise ValueError('use unrestricted=True for nonzero spin')
    if mol.nelectron < 1 or max(mol.nelec) > mol.nao:
        raise ValueError('invalid number of electrons for the AO basis')
    if (not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('max_cycle must be a positive integer')
    if (not isinstance(newton_cycles, Integral) or isinstance(newton_cycles, bool)
            or newton_cycles < 0):
        raise ValueError('newton_cycles must be a nonnegative integer')
    conv_tol = _positive(conv_tol, 'conv_tol')
    if conv_tol_grad is not None:
        conv_tol_grad = _positive(conv_tol_grad, 'conv_tol_grad')
    # Use the same initial density on both backends, also for finite nuclei.
    host_mf = (scf.uhf.UHF if uhf else scf.hf.RHF)(mol)
    if dm0 is None:
        dm0 = host_mf.get_init_guess()
    dm0 = ints._density(dm0)
    if dm0.ndim != (3 if uhf else 2) or (uhf and len(dm0) != 2):
        raise ValueError('initial density shape must match the spin reference')
    if xp is np:
        mf, kernel = host_mf, scf.hf.kernel
    else:
        from gpu4pyscf.scf import hf as ghf, uhf as guhf
        mf, kernel = (guhf.UHF if uhf else ghf.RHF)(mol), ghf._kernel
    lib.set_class(mf, (_ProjectedHF, mf.__class__))
    mf.integrals = ints
    mf.direct_scf, mf.chkfile = False, None
    mf.max_cycle, mf.conv_tol = int(max_cycle), conv_tol
    converged, e, eps, coeff, occ = kernel(
        mf, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad, dm0=dm0, dump_chk=False)
    extra = 0
    if not converged and newton_cycles:
        from ._x2c_orbitals import polish
        e, eps, coeff, extra = polish(ints, coeff, occ, conv_tol,
                                      conv_tol_grad or np.sqrt(conv_tol), newton_cycles)
    elif not converged:
        raise RuntimeError('spin-free X2C Coulomb SCF did not converge')
    dm = xp.asarray(mf.make_rdm1(coeff, occ))
    one, two = ints.energy(dm)
    nuc = float(mol.energy_nuc())
    if not np.isfinite(e) or abs(float(e)-one-two-nuc) > 1.e-8*max(1., abs(two)):
        raise ArithmeticError('inconsistent projected SCF energy')
    nuclear = nuc - mol.atom_charges() @ (mol.atom_coords() - ints.origin) @ ints.field
    fock = ints.hcore + mf.get_veff(dm=dm)
    fds = fock @ dm @ ints.overlap
    residual = float(xp.linalg.norm(fds - fds.swapaxes(-1, -2)))
    if not np.isfinite(residual):
        raise ArithmeticError('nonfinite SCF residual')
    return Result(ints, uhf, float(one+two+nuclear), one, two, float(nuclear),
                  xp.asarray(eps), xp.asarray(coeff), xp.asarray(occ), dm,
                  residual, int(mf.cycles)+extra, extra)

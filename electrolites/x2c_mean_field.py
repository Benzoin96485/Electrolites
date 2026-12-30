"""Molecular mean-field X2C from spin-free Dirac-Coulomb RHF or UHF.

Use the supplied AO basis for both components. The positive-energy
space follows the molecular Fock matrix throughout the four-component
SCF. A polar transformation after convergence gives the two-component
coefficients, projected core, projected Fock and both component maps.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf import lib, scf

from . import efg_hfc, x2c_coulomb as fixed
from . import _sf_dhf as dhf
from ._population import host, real_array

__all__ = ['solve', 'Result', 'Gradient']


class _System(fixed._MolecularSystem):
    block_size = None

    def __init__(self, helper, field, origin, max_memory):
        self.mol = self.xmol = mol = helper.mol
        self.helper = helper
        self.xp = xp = helper.xp
        self.field, self.origin = field, origin
        self.field.flags.writeable = self.origin.flags.writeable = False
        self.max_memory = max_memory
        self._built = self._signature()
        # All four-component orbitals are variational in the same AO space.
        self.maps = maps = fixed._Maps(helper)
        tr = self.tr = maps.tr
        self.c = c = tr.c
        if not tr.full:
            raise ValueError('use linearly independent AOs for molecular mean-field X2C')
        self.n = n = mol.nao
        if mol.nelectron < 1 or max(mol.nelec) > n or min(mol.nelec) < 0:
            raise ValueError('invalid number of electrons for the AO basis')
        self.zero = xp.zeros((n, n))
        # Resolving a small kinetic eigenvalue in a spectrum spanning many
        # decades loses relative accuracy. Recompute the kinetic metric from
        # AO integrals before building the rest-mass-subtracted Hamiltonian.
        t2 = 2.*xp.asarray(mol.intor_symmetric('int1e_kin'))
        u = tr.b/maps.p
        self._guess_rotation = xp.linalg.cholesky(u.T @ t2 @ u).T
        q = xp.linalg.inv(self._guess_rotation)
        self.ao = dhf.blocks(tr.b, self.zero, u @ q)
        r = q/maps.p[:, None]
        ss = r.T @ tr.w @ r - 2.*c*c*xp.eye(n)
        self.h = dhf.blocks(tr.v, c*tr.b.T @ t2 @ self.ao[n:, n:], ss)
        self.g = dhf.Coulomb(mol, xp, max_memory)
        self.nelec = tuple(map(int, mol.nelec))
        self.nuclear = float(mol.energy_nuc() -
                             mol.atom_charges() @ (mol.atom_coords()-origin) @ field)

    def guess(self, dm0, unrestricted):
        """Embed an AO guess in the one-electron positive-energy subspace."""
        xp, mol = self.xp, self.mol
        if dm0 is None:
            mf = (scf.uhf.UHF if unrestricted else scf.hf.RHF)(mol)
            dm0 = mf.get_init_guess()
        d = real_array(xp, dm0, 'initial AO density')
        n = self.n
        if (d.shape != ((2, n, n) if unrestricted else (n, n))
                or not bool(xp.allclose(d, d.swapaxes(-1, -2), atol=1.e-9, rtol=1.e-10))):
            raise ValueError('give a symmetric AO density for RHF or two for UHF')
        if not unrestricted:
            d = .5*xp.stack([d, d])
        dec = self.maps.dec
        u = xp.vstack((dec.r, self._guess_rotation @ dec.x @ dec.r)) @ self.tr.binv
        return u @ d @ u.T

    def potential(self, d):
        """Four-component effective potential in the orthonormal RKB basis."""
        j, k = self.g.jk(self.ao @ d @ self.ao.T)
        return self.ao.T @ (j-k) @ self.ao


@dataclass(frozen=True, repr=False)
class Result:
    """Stationary spin-free mean field and its molecular X2C transformation.

    Arrays use an explicit (alpha, beta) axis even for RHF. density is
    the total set of two spin densities over the original AOs. The
    rectangular map [large; small] embeds each spin into the basis of
    (AO values, AO gradients), with all kinetic factors in small.
    """
    _system: _System
    unrestricted: bool
    e_tot: float
    e_one: float
    e_two: float
    e_nuclear: float
    mo_energy: object
    negative_energy: object
    mo_coeff: object
    mo_occ: object
    fock: object
    hcore: object
    density: object
    large: object
    small: object
    rkb_density: object
    residual: float
    cycles: int
    projection_error: float

    @property
    def mol(self):
        return self._system.mol

    @property
    def backend(self):
        return 'cpu' if self._system.xp is np else 'gpu'

    @property
    def gap(self):
        """Minimum energy gap to the negative branch over both spins in Eh."""
        return float((self.mo_energy[:, 0] - self.negative_energy[:, -1]).min())

    @property
    def workspace_mb(self):
        return self._system.g.workspace_mb

    def gradient(self, atoms=None, *, components=False):
        """Stationary Dirac-Coulomb derivative in Eh/bohr in the given atom order."""
        return _gradient(self, atoms, components)

    def _electric(self, v, w):
        """Stationarity includes rotations into the negative-energy space."""
        xp, n = self._system.xp, self._system.n
        d = self.rkb_density.sum(axis=0)
        return host(xp.einsum('xij,ij->x', xp.asarray(v), d[:n, :n]) +
                    xp.einsum('xij,ij->x', xp.asarray(w), d[n:, n:]))

    def dipole(self, origin=None):
        """Total dipole in e bohr, including nuclei and both components."""
        system = self._system
        system._check()
        origin = system.origin if origin is None else fixed._vector(origin, 'origin')
        nuclear = self.mol.atom_charges() @ (self.mol.atom_coords() - origin)
        return nuclear - self._electric(*system.helper.dipole_operator(origin))

    def efg(self, atoms=None, *, quad_moments=None):
        """EFG in au and contact density in bohr^-3 at the selected nuclei."""
        system = self._system
        system._check()
        atoms = system._atoms(atoms)
        operators = system.helper.field_gradient_operator
        values = [self._electric(*operators(k)).reshape(3, 3) for k in atoms]
        return efg_hfc._efg_records(self.mol, atoms, values, quad_moments,
                                    lib.logger.new_logger(self.mol))

    def hfc(self, atoms=None, *, magnetization='charge', g_factors=None):
        """Spin hyperfine tensor from the large-small transition density, MHz."""
        from .magnetic_pc import _Magnetic
        system = self._system
        system._check()
        if self.mol.spin <= 0:
            raise ValueError('spin hyperfine requires a positive molecular spin')
        xp, n = system.xp, system.n
        density = self.rkb_density
        dls = density[0, :n, n:]-density[1, :n, n:]
        op = _Magnetic(system.helper, 2)
        result = []
        for k in system._atoms(atoms):
            f, rho, zeta = op._field(k, magnetization, self.density[0]-self.density[1])
            isotope, g, scale = efg_hfc._hyperfine_site(self.mol, k, g_factors)
            if not np.isfinite(scale):
                raise ValueError('expected a finite nuclear g factor')
            a = 4.*system.c*scale*host(xp.einsum('abij,ij->ab', f, dls))
            iso = np.trace(a)/3.
            dip = .5*(a+a.T)-np.eye(3)*iso
            result.append(dict(atom=k, symbol=self.mol.atom_pure_symbol(k), isotope=isotope,
                               g_N=g, A=a, A_iso=iso, A_dip=dip, A_antisym=.5*(a-a.T),
                               principal_dip=np.linalg.eigvalsh(dip),
                               rho_spin=float(rho), magnetization_zeta=zeta))
        return result


def _finish(system, unrestricted, d, f, h, energies, residual, cycles):
    xp, b, bi = system.xp, system.tr.b, system.tr.binv
    n = system.n
    eps, pos, negative = dhf.positive(f, system.c)
    u = dhf.decouple(pos)
    occ = (xp.arange(n) < xp.asarray(system.nelec)[:, None]).astype(xp.float64)
    coeff = b @ u.swapaxes(1, 2) @ pos
    embed = system.ao @ u @ bi
    p = u @ bi
    pt = p.swapaxes(1, 2)
    fock, hcore = pt @ f @ p, pt @ h @ p
    # Keep the actual SCF density. Tiny differences with reoccupied
    # canonical orbitals are bounded separately by the SCF tolerance.
    q = b @ u.swapaxes(1, 2)
    density = q @ d @ q.swapaxes(1, 2)
    raw = system.ao @ d @ system.ao.T
    s = system.maps.overlap
    test = pt @ p
    e1, e2 = energies
    projected = .5*float(xp.sum((hcore+fock)*density))
    defect = max(abs(projected-e1-e2), float(xp.max(abs(test-s))),
                 float(xp.max(abs(p @ density @ pt-d))))
    if not defect < max(5.e-8, 5.*residual):
        raise ArithmeticError('molecular X2C transformation loses norm, density or energy')
    nuc = system.nuclear
    return Result(system, unrestricted, e1+e2+nuc, e1, e2, nuc,
                  eps, negative, coeff, occ, fock, hcore, density,
                  embed[:, :n], embed[:, n:], raw, residual, cycles, defect)


def _kernel(system, unrestricted, dm0, conv_tol, conv_tol_grad, max_cycle, perturbation=None):
    xp = system.xp
    d = system.guess(dm0, unrestricted)
    h = xp.broadcast_to(system.h, d.shape)
    if perturbation is not None:
        h = h + system.ao.T @ perturbation @ system.ao
    diis = dhf.Extrapolator(xp)
    previous = np.inf
    for it in range(1, max_cycle+1):
        v = system.potential(d)
        f = h + v
        f = .5*(f + f.swapaxes(1, 2))
        e1, e2 = float(xp.sum(h*d)), .5*float(xp.sum(v*d))
        fd = f @ d
        error = fd - fd.swapaxes(1, 2)
        residual = float(xp.linalg.norm(error))
        if not np.isfinite(e1+e2+residual):
            raise ArithmeticError('nonfinite four-component energy or residual')
        if residual < conv_tol_grad and abs(e1+e2-previous) < conv_tol:
            # A zero commutator alone also admits a determinant in the
            # negative branch or a non-Aufbau occupation at a crossing.
            _, pos, _ = dhf.positive(f, system.c)
            canonical = dhf.occupied(pos, system.nelec)
            if float(xp.linalg.norm(d-canonical)) <= max(1.e-7, 10.*conv_tol_grad):
                return _finish(system, unrestricted, d, f, h, (e1, e2), residual, it)
        trial = diis.update(f, error)
        _, pos, _ = dhf.positive(trial, system.c)
        d = dhf.occupied(pos, system.nelec)
        previous = e1+e2
    raise RuntimeError(f'spin-free Dirac-Coulomb SCF did not converge in {max_cycle} '
                       f'cycles (commutator norm {residual:.3g})')


def solve(mol, *, unrestricted=None, dm0=None, light_speed=None, gpu=False,
          max_memory=None, field=(0., 0., 0.), origin=(0., 0., 0.),
          conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=120):
    """Solve the scalar Dirac-Coulomb equations and decouple the final Fock.

    The supplied basis specifies both the large and small spaces, with
    restricted kinetic balance. No automatic uncontracting. For a fixed
    projector comparison use x2c_coulomb.solve(..., uncontract=False).
    dm0 is an ordinary AO guess (spin blocks for UHF). The energy in
    hartree subtracts the rest mass and includes the external field.
    """
    helper, field, origin = fixed._helper(mol, False, light_speed, gpu, field, origin)
    uhf = bool(mol.spin) if unrestricted is None else fixed._boolean(unrestricted, 'unrestricted')
    if mol.spin and not uhf:
        raise ValueError('use unrestricted=True for nonzero spin')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    budget = mol.max_memory if max_memory is None else max_memory
    system = _System(helper, field, origin, fixed._positive(budget, 'max_memory'))
    return _kernel(system, uhf, dm0, fixed._positive(conv_tol, 'conv_tol'),
                   fixed._positive(conv_tol_grad, 'conv_tol_grad'), int(max_cycle))


@dataclass(frozen=True)
class Gradient:
    """Nuclear energy derivatives in the RKB basis, in Eh/bohr."""
    atoms: tuple
    one: np.ndarray
    interaction: np.ndarray
    pulay: np.ndarray
    nuclear: np.ndarray

    @property
    def total(self):
        return self.one + self.interaction + self.pulay + self.nuclear


def _gradient(state, atoms, components):
    from pyscf.grad.rhf import grad_nuc
    from ._x2c_gradient import centers, core_derivatives, interaction

    system = state._system
    system._check()
    mol, xp = system.mol, system.xp
    n, c = system.n, system.c
    atoms = centers(mol, atoms, components)
    # The four-component energy is stationary with respect to rotations
    # into the negative branch as well. There is no separate map term.
    embed = xp.concatenate((state.large, state.small), axis=1)
    weighted = state.density @ state.fock @ state.density
    w = (embed @ weighted @ embed.swapaxes(1, 2)).sum(axis=0)
    d = state.rkb_density.sum(axis=0)
    derivatives = core_derivatives(system)
    out = xp.zeros((2, len(atoms), 3))
    for row, k in enumerate(atoms):
        ds, dt, dv, dw = (xp.asarray(x) for x in derivatives(k))
        # In the (chi, grad chi) representation, h_LS=2c T,
        # h_SS=W-4c^2 T, S_SS=2T. Combine terms before tracing.
        out[0, row] = (xp.einsum('xij,ij->x', dv, d[:n, :n])
                       + xp.einsum('xij,ij->x', dw, d[n:, n:])
                       + 4*c*xp.einsum('xij,ij->x', dt, d[:n, n:]-c*d[n:, n:]))
        out[1, row] = (-xp.einsum('xij,ij->x', ds, w[:n, :n])
                       - 2*xp.einsum('xij,ij->x', dt, w[n:, n:]))
    one, pulay = host(out)
    slices = (slice(n), slice(n, 2*n))
    blocks = [[state.rkb_density[:, a, b] for b in slices] for a in slices]
    two = interaction(system, blocks, atoms, system.max_memory,
                      reserve=8*(5*system.g.ll.size + n**4 + 100*n*n))
    nuclear = grad_nuc(mol, list(atoms)) - mol.atom_charges()[list(atoms), None]*system.field
    result = Gradient(atoms, one, two, pulay, nuclear)
    if not np.isfinite(result.total).all():
        raise ArithmeticError('nonfinite spin-free RKB gradient')
    return result if components else result.total

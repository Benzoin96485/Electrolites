"""All-electron Dirac-Coulomb Hartree-Fock and molecular spinor decoupling.

Use spherical or Cartesian spatial AOs with spin ordered as [alpha, beta]
inside each large and small component. The AO-gradient basis absorbs the
kinetic factors in the small coefficients. No Gaunt or Breit interaction.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf import scf

from . import _sf_dhf as dhf
from . import _spinor_eri as eri
from . import x2c_coulomb as fixed
from ._population import array_module, host
from ._sf_dhf import adjoint

__all__ = ['solve', 'scan_axes', 'Result', 'time_reversal']


def time_reversal(matrix, *, components=2):
    """Apply spin-1/2 time reversal to an AO matrix with 2 or 4 components."""
    if (not isinstance(components, Integral) or components not in (2, 4)
            or getattr(matrix, 'ndim', 0) != 2 or matrix.shape[0] != matrix.shape[1]):
        raise ValueError('expected a square two- or four-component matrix')
    xp = array_module(matrix)
    if not matrix.shape[0] or matrix.shape[0] % components:
        raise ValueError('incompatible number of spinor components')
    n = matrix.shape[0]//components
    idx = xp.arange(matrix.shape[0])
    partner = xp.where((idx//n) % 2 == 0, idx+n, idx-n)
    sign = xp.where(partner > idx, -1., 1.)
    return matrix[partner[:, None], partner].conj()*sign[:, None]*sign


def _paired(a):
    return .5*(a+time_reversal(a, components=4))


def _hermitian(a):
    return .5*(a+adjoint(a))


def _trace(f, d):
    xp = array_module(d)
    return float(xp.sum(f*d.T).real)


def _spin_free(xp, a):
    return xp.kron(xp.eye(2), a)


def _orthogonalizer(xp, s):
    """Scale before Cholesky so tight kinetic functions retain their partners."""
    norm = xp.sqrt(s.diagonal())
    a = s/norm[:, None]/norm
    if not float(xp.linalg.eigvalsh(a)[0]) > 1.e-12:
        raise ValueError('use linearly independent spatial AOs')
    c = xp.linalg.cholesky(a).T
    b = xp.linalg.inv(c)/norm[:, None]
    if not float(xp.max(abs(b.T@s@b-xp.eye(len(s))))) < 1.e-7:
        raise ValueError('inaccurate metric in the RKB orthogonalization')
    return b, c*norm


class _Core(fixed._MolecularSystem):
    """Orthogonal RKB Hamiltonian with the full small-component Pauli terms."""
    block_size = None

    def _signature(self):
        return super()._signature()+(self.qfield.tobytes(),)

    def __init__(self, helper, field, origin, max_memory, qfield=None):
        from . import multipole
        self.qfield = multipole._vector(qfield, 6, 'qfield')
        self.qfield.flags.writeable = False
        self.mol = self.xmol = mol = helper.mol
        self.helper = helper
        self.xp = xp = helper.xp
        self.field, self.origin = field, origin
        self.field.flags.writeable = self.origin.flags.writeable = False
        self.max_memory = max_memory
        self._built = self._signature()
        n, m = mol.nao, 2*mol.nao
        self.n, self.m, self.nelec = n, m, mol.nelectron
        if not 0 < self.nelec <= m or min(mol.nelec) < 0 or max(mol.nelec) > n:
            raise ValueError('invalid electron count for the spinor space')
        if any(mol.bas_kappa(i) for i in range(mol.nbas)):
            raise NotImplementedError('use common spatial AOs with kappa=0')
        self.c = c = helper.light_speed
        self.q = eri.quaternion(xp)
        # The molecular spinor problem does not need an intermediate
        # spin-free one-electron projector. Rotate the original metric
        # blocks independently and subtract the rest mass in that frame.
        s = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
        t = 2*xp.asarray(mol.intor_symmetric('int1e_kin'))
        left, back = _orthogonalizer(xp, s)
        right, _ = _orthogonalizer(xp, t)
        self.binv = _spin_free(xp, back)
        self.overlap = _spin_free(xp, s)
        self.ao = dhf.blocks(_spin_free(xp, left), xp.zeros((m, m)), _spin_free(xp, right))
        v = mol.intor_symmetric('int1e_nuc')
        w = mol.intor('int1e_spnucsp').reshape(4, n, n)
        if np.any(field):
            with mol.with_common_orig(origin):
                v += np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r'))
                a = mol.intor('int1e_sprsp').reshape(3, 4, n, n)
                w += np.einsum('x,xkij->kij', field, a)
        ll = _spin_free(xp, left.T@xp.asarray(v)@left)
        ls = _spin_free(xp, c*(left.T@t@right))
        core = right.T@xp.asarray(w[[3, 0, 1, 2]])@right
        self.h = _hermitian(dhf.blocks(ll, ls, eri.matrix(self.q, core)-2.*c*c*xp.eye(m)))
        self.nuclear = float(mol.energy_nuc() -
                             mol.atom_charges() @ (mol.atom_coords()-origin) @ field)
        if np.any(self.qfield):
            from ._spinor_qfield import _weighted
            pert = _weighted(self, mol)
            self.h += _hermitian(self.ao.T @ pert @ self.ao)
            self.nuclear -= float(self.qfield @ multipole._nuclear(mol, origin)[3:])

    @property
    def field_gradient(self):
        """Hessian of the scalar one-electron external potential."""
        xx, yy, zz, xy, xz, yz = self.qfield
        return np.array([[2*xx, xy, xz], [xy, 2*yy, yz], [xz, yz, 2*zz]])


class _System(_Core):
    """Dirac-Coulomb mean field in the kinetic-balance basis."""

    def __init__(self, helper, field, origin, max_memory, qfield=None):
        super().__init__(helper, field, origin, max_memory, qfield)
        self.g = eri.Coulomb(self.mol, self.xp, max_memory)

    def guess(self, dm0, paired):
        xp, n, m = self.xp, self.n, self.m
        if dm0 is None:
            dm0 = (scf.hf.RHF if paired else scf.uhf.UHF)(self.mol).get_init_guess()
            if not paired and self.mol.spin and np.linalg.norm(dm0[0]-dm0[1]) < 1.e-10:
                # MINAO can be exactly paired on an odd-electron molecule.
                # Use the requested collinear populations to choose a common
                # initial orientation in the degenerate spinor space.
                total = dm0.sum(axis=0)
                norm = np.einsum('ij,ji', total, self.mol.intor_symmetric('int1e_ovlp'))
                if norm > 1.e-10:
                    dm0 = np.asarray(self.mol.nelec)[:, None, None]*total/norm
        d = xp.asarray(dm0, dtype=xp.complex128)
        if d.shape == (2, n, n):
            d = dhf.blocks(d[0], xp.zeros((n, n)), d[1])
        elif d.shape == (n, n) and paired:
            d = .5*_spin_free(xp, d)
        if (d.shape != (m, m) or not bool(xp.all(xp.isfinite(d)))
                or not bool(xp.allclose(d, adjoint(d), rtol=0., atol=1.e-9))):
            raise ValueError('give a finite Hermitian two-component density or collinear blocks')
        if paired and not bool(xp.allclose(time_reversal(d), d, rtol=0., atol=1.e-8)):
            raise ValueError('paired SCF requires a time-reversal symmetric guess')
        _, p, _ = dhf.positive(self.h[None], self.c)
        u = dhf.decouple(p)[0] @ self.binv
        return _hermitian(u @ d @ adjoint(u))

    def potential(self, d):
        j, k = self.g.jk(self.ao @ d @ self.ao.T)
        return self.ao.T @ (j-k) @ self.ao

    def canonical(self, f, previous):
        e, p, negative = dhf.positive(f[None], self.c)
        e, p, k = e[0], p[0], self.nelec
        if k < self.m and float(e[k]-e[k-1]) < 1.e-10:
            # Keep the preceding orientation when a Kramers pair straddles
            # the frontier. Do not track through a resolved energy crossing.
            xp = self.xp
            first = int(xp.count_nonzero(e < e[k-1]-1.e-10))
            end = int(xp.count_nonzero(e <= e[k-1]+1.e-10))
            q = p[:, first:end]
            _, v = xp.linalg.eigh(adjoint(q) @ previous @ q)
            p[:, first:end] = q @ v[:, ::-1]
        return e, p, negative[0]

    def occupied(self, f, previous):
        _, p, _ = self.canonical(f, previous)
        k = self.nelec
        return p[:, :k] @ adjoint(p[:, :k])


@dataclass(frozen=True, repr=False)
class Result:
    """Two-component AO orbitals and their raw four-component embedding."""
    _system: _System
    paired: bool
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
    newton_steps: int
    projection_error: float

    @property
    def mol(self):
        return self._system.mol

    @property
    def backend(self):
        return 'cpu' if self._system.xp is np else 'gpu'

    @property
    def gap(self):
        return float(self.mo_energy[0]-self.negative_energy[-1])

    @property
    def workspace_mb(self):
        return self._system.g.workspace_mb

    @property
    def time_reversal_error(self):
        """Maximum difference of the two-component density from its partner."""
        xp = self._system.xp
        return float(xp.max(xp.abs(self.density-time_reversal(self.density))))

    def stability(self, *, tolerance=1.e-9, max_memory=None):
        """Dense unrestricted orbital curvature after eliminating the negative space.

        Returns the electronic and fixed-positive-space eigenvalues in Eh,
        and counts below -tolerance or within tolerance of zero. Cost grows
        cubically in twice the occupied times complement dimension.
        """
        from ._spinor_newton import stability
        budget = self._system.max_memory if max_memory is None else max_memory
        return stability(self, fixed._positive(tolerance, 'tolerance'),
                         fixed._positive(budget, 'max_memory'))

    def stabilize(self, *, tolerance=1.e-9, conv_tol_grad=1.e-8, max_cycle=32, max_memory=None):
        """Relax negative electronic modes by an unrestricted local min-max search.

        Return a dictionary with the resulting state, per-step history and
        unrestricted curvature. When both signs of the lowest unstable
        mode predict a decrease, try both. The history records the changes
        in energy (trial_changes in Eh) for converged trials and the count
        of failed inner solves (failed_trials) at the accepted radius.
        Choose the lower admissible trial. A stable result is local to
        this AO basis.
        The new density may break time reversal. Uses the same dense
        workspace as stability(), once per accepted orbital step.
        """
        from ._spinor_newton import stabilize
        if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
            raise ValueError('max_cycle must be a positive integer')
        budget = self._system.max_memory if max_memory is None else max_memory
        return stabilize(self, fixed._positive(tolerance, 'tolerance'),
                         fixed._positive(conv_tol_grad, 'conv_tol_grad'),
                         int(max_cycle), fixed._positive(budget, 'max_memory'))

    def response(self, frequency=0., *, damping=0., negative=True, origin=None, density=False,
                 fixed_axis=False, max_memory=None):
        """Dirac-Coulomb TDHF electric response at one or more energies in Eh.

        Return the spinor_response.Result including the complex polarizability
        in atomic units. Include negative-energy rotations by default.
        """
        from .spinor_response import kernel
        return kernel(self, frequency, damping=damping, negative=negative, origin=origin,
                      density=density, fixed_axis=fixed_axis, max_memory=max_memory)

    def magnetic_response(self, frequency=0., *, atoms=None, damping=0., negative=True,
                          origin=None, magnetization='charge', density=False,
                          fixed_axis=False, max_memory=None):
        """Common-gauge magnetizability and nuclear shielding in fixed RKB."""
        from .spinor_magnetic_response import kernel
        return kernel(self, frequency, atoms=atoms, damping=damping, negative=negative,
                      origin=origin, magnetization=magnetization, density=density,
                      fixed_axis=fixed_axis, max_memory=max_memory)

    def london_response(self, atoms=None, *, gauge='london', balance='rmb', origin=None,
                        magnetization='charge', density=False, max_memory=None):
        """Static magnetizability and shielding with magnetic-basis derivatives."""
        from .spinor_london_response import kernel
        return kernel(self, atoms, gauge=gauge, balance=balance, origin=origin,
                      magnetization=magnetization, density=density, max_memory=max_memory)

    def spin_spin(self, pairs=None, *, masses=None, magnetization='charge', negative=True,
                  fixed_axis=False, density=False, max_memory=None):
        """Indirect nuclear spin-spin couplings in a fixed RKB basis."""
        from .spinor_ssc import kernel
        return kernel(self, pairs, masses=masses, magnetization=magnetization,
                      negative=negative, fixed_axis=fixed_axis, density=density,
                      max_memory=max_memory)

    def rotation(self, atoms=None, *, mass=None, g_factors=None, magnetization='charge',
                 negative=True, density=False, max_memory=None):
        """Equilibrium nuclear spin-rotation tensors and the molecular rotational g."""
        from .spinor_rotation import kernel
        return kernel(self, atoms, mass=mass, g_factors=g_factors, magnetization=magnetization,
                      negative=negative, density=density, max_memory=max_memory)

    def velocity(self, frequency=0., *, damping=0., negative=True, origin=None, current='dirac',
                 regularize=True, density=False, fixed_axis=False, max_memory=None):
        """Electric response to c alpha or a projected commutator current."""
        from .spinor_velocity import kernel
        return kernel(self, frequency, damping=damping, negative=negative, origin=origin,
                      current=current, regularize=regularize, density=density,
                      fixed_axis=fixed_axis, max_memory=max_memory)

    def multipole(self, frequency=0., *, damping=0., negative=True, origin=None, density=False,
                  fixed_axis=False, max_memory=None):
        """Joint response to the three dipole and six raw quadrupole fields."""
        from .spinor_multipole import kernel
        return kernel(self, frequency, damping=damping, negative=negative, origin=origin,
                      density=density, fixed_axis=fixed_axis, max_memory=max_memory)

    def quadratic(self, frequency=(0., 0.), *, damping=0., negative=True, origin=None,
                  density=False, max_memory=None):
        """First hyperpolarizability for two incoming electric fields in atomic units."""
        from .spinor_quadratic import kernel
        return kernel(self, frequency, damping=damping, negative=negative, origin=origin,
                      density=density, max_memory=max_memory)

    def raman(self, frequency=0., *, damping=0., atoms=None, translation=True, max_memory=None):
        """Analytic static dipole and dispersive polarizability gradients per bohr."""
        from .spinor_raman import kernel
        return kernel(self, frequency, damping=damping, atoms=atoms, translation=translation,
                      max_memory=max_memory)

    def vcd(self, hessian=None, *, mass=None, cutoff=0., gauge='london', balance='rmb',
            origin=None, max_memory=None):
        """Harmonic IR and VCD strengths for a paired Dirac-Coulomb state."""
        from .spinor_vcd import kernel
        return kernel(self, hessian, mass=mass, cutoff=cutoff, gauge=gauge,
                      balance=balance, origin=origin, max_memory=max_memory)

    def nuclear_response(self, atoms=None, *, directions=None, max_memory=None):
        """First derivatives of the RKB density, Fock matrix and dipole per bohr."""
        from .spinor_hessian import response
        return response(self, atoms, directions=directions, max_memory=max_memory)

    def hessian(self, atoms=None, *, components=False, max_memory=None):
        """Relaxed Dirac-Coulomb energy Hessian in Eh/bohr²."""
        from .spinor_hessian import kernel
        return kernel(self, atoms, components=components, max_memory=max_memory)

    def gradient(self, atoms=None, *, components=False, translation=True):
        """Stationary Dirac-Coulomb nuclear derivatives in Eh/bohr.

        For a full set of centers, translation=True recovers one two-body
        derivative by translation invariance. Pass False to evaluate every
        center independently. Other terms always use explicit derivatives.
        """
        from ._spinor_gradient import gradient
        return gradient(self, atoms, components, fixed._boolean(translation, 'translation'))

    def _electric(self, ll, ss):
        """Expectation of base scalar and scalar/vector small-component operators."""
        system = self._system
        xp, m = system.xp, system.m
        d = self.rkb_density
        values = []
        for a, b in zip(ll, ss, strict=True):
            op = eri.matrix(system.q, xp.asarray(b)[[3, 0, 1, 2]])
            values.append(xp.sum(_spin_free(xp, xp.asarray(a))*d[:m, :m].T)
                          + xp.sum(op*d[m:, m:].T))
        return host(xp.stack(values).real)

    def dipole(self, origin=None):
        """Total dipole in e bohr with the complete Pauli electric term."""
        system = self._system
        system._check()
        m, n = self.mol, system.n
        origin = system.origin if origin is None else fixed._vector(origin, 'origin')
        with m.with_common_orig(origin):
            ll = m.intor_symmetric('int1e_r')
            ss = m.intor('int1e_sprsp').reshape(3, 4, n, n)
        return m.atom_charges() @ (m.atom_coords()-origin)-self._electric(ll, ss)

    def efg(self, atoms=None, *, quad_moments=None):
        """EFG and contact density including the three small-component cross products."""
        from .spinor_efg import kernel
        return kernel(self, atoms, quad_moments=quad_moments)

    def efg_grad(self, atoms=None, *, quad_moments=None, directions=None, max_memory=None):
        """Analytic EFG, quadrupole and contact derivatives for selected probes."""
        from .spinor_efg import gradients
        return gradients(self, atoms, quad_moments=quad_moments, directions=directions,
                         max_memory=max_memory)

    def project(self, operator):
        """Transform a raw four-component one-body operator to the molecular AO space."""
        system = self._system
        system._check()
        xp, n = system.xp, system.n
        a = xp.asarray(operator)
        if a.shape[-2:] != (4*n, 4*n) or not bool(xp.all(xp.isfinite(a))):
            raise ValueError('use a finite raw four-component operator')
        r = xp.vstack((self.large, self.small))
        return adjoint(r) @ a @ r


def _finish(system, d, h, f, e1, e2, paired, residual, cycles, steps):
    xp, m = system.xp, system.m
    eps, pos, neg = system.canonical(f, d)
    u = dhf.decouple(pos[None])[0]
    p = u @ system.binv
    r = system.ao @ p
    v = system.ao[:m, :m] @ adjoint(u)
    coeff, density = v @ pos, v @ d @ adjoint(v)
    occ = (xp.arange(m) < system.nelec).astype(xp.float64)
    core, fock = adjoint(p) @ h @ p, adjoint(p) @ f @ p
    raw = system.ao @ d @ system.ao.T
    target = .5*_trace(core+fock, density)
    defect = max(abs(target-e1-e2), float(xp.max(xp.abs(adjoint(p) @ p-system.overlap))),
                 float(xp.max(xp.abs(p @ density @ adjoint(p)-d))))
    if not defect < max(5.e-8, 5.*residual):
        raise ArithmeticError('spinor projection loses norm, density or energy')
    enuc = system.nuclear
    return Result(system, paired, e1+e2+enuc, e1, e2, enuc, eps, neg,
                  coeff, occ, fock, core, density, r[:m], r[m:], raw, residual, cycles, steps, defect)


def _kernel(system, paired, dm0, conv_tol, conv_tol_grad, max_cycle, perturbation=None, newton=True):
    xp = system.xp
    d = system.guess(dm0, paired)
    h = system.h
    if perturbation is not None:
        h = h + system.ao.T @ perturbation @ system.ao
    diis = dhf.Extrapolator(xp)
    previous = best = np.inf
    steps = last = 0
    for it in range(1, max_cycle+1):
        v = system.potential(d)
        f = _hermitian(h+v)
        if paired:
            f = _paired(f)
        e1, e2 = _trace(h, d), .5*_trace(v, d)
        fd = f @ d
        error = fd-adjoint(fd)
        residual = float(xp.linalg.norm(error))
        if not np.isfinite(e1+e2+residual):
            raise ArithmeticError('nonfinite RKB spinor energy or residual')
        if residual < conv_tol_grad and abs(e1+e2-previous) < conv_tol:
            occ = system.occupied(f, d)
            if float(xp.linalg.norm(d-occ)) <= max(1.e-7, 10.*conv_tol_grad):
                return _finish(system, d, h, f, e1, e2, paired, residual, it, steps)
        if residual < best:
            best, last, best_d = residual, it, d
        if newton and (steps or (it >= 20 and it-last >= 5 and best < 1.e-4)):
            from ._spinor_newton import Rotations
            if not steps:
                d = best_d
                f = _hermitian(h+system.potential(d))
            d = _hermitian(Rotations(system, d, f).step())
            steps += 1
        else:
            trial = diis.update(f, error)
            d = system.occupied(trial, d)
        if paired:
            d = _paired(d)
        previous = e1+e2
    raise RuntimeError(f'spinor Dirac-Coulomb SCF did not converge in {max_cycle} cycles '
                       f'(commutator norm {residual:.3g})')


def _setup(mol, paired, light_speed, gpu, max_memory, field, origin, conv_tol, conv_tol_grad,
           max_cycle, newton, qfield=None):
    helper, field, origin = fixed._helper(mol, False, light_speed, gpu, field, origin)
    paired = (mol.spin == 0) if paired is None else fixed._boolean(paired, 'paired')
    if paired and mol.spin:
        raise ValueError('paired spinors require a zero-spin input')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    newton = fixed._boolean(newton, 'newton')
    budget = mol.max_memory if max_memory is None else max_memory
    system = _System(helper, field, origin, fixed._positive(budget, 'max_memory'), qfield)
    return dict(system=system, paired=paired, conv_tol=fixed._positive(conv_tol, 'conv_tol'),
                conv_tol_grad=fixed._positive(conv_tol_grad, 'conv_tol_grad'),
                max_cycle=int(max_cycle), newton=newton)


def solve(mol, *, paired=None, dm0=None, light_speed=None, gpu=False, max_memory=None,
          field=(0., 0., 0.), origin=(0., 0., 0.), conv_tol=1.e-11, conv_tol_grad=1.e-8,
          max_cycle=120, newton=True, qfield=None):
    """Optimize a positive-energy determinant and decouple the complex Fock matrix.

    The supplied basis is used as given. paired=True imposes time reversal
    for a closed-shell reference. Otherwise the spinors are unrestricted.
    mol.spin sets the initial population and does not constrain the final
    magnetization. dm0 may be a complex two-component AO matrix or two
    real collinear blocks. A paired guess may also be spin-summed.
    qfield adds the six coefficients of xx, yy, zz, xy, xz, yz to the
    one-electron potential around origin in bohr, with opposite nuclear
    coupling. Each mixed coefficient occurs only once.
    If DIIS stalls near stationarity, newton=True uses a real-linear
    Krylov orbital refinement within the same total iteration limit.
    """
    options = _setup(mol, paired, light_speed, gpu, max_memory, field, origin,
                     conv_tol, conv_tol_grad, max_cycle, newton, qfield)
    return _kernel(dm0=dm0, **options)


def scan_axes(mol, axes=None, *, light_speed=None, gpu=False, max_memory=None,
              field=(0., 0., 0.), origin=(0., 0., 0.), conv_tol=1.e-11,
              conv_tol_grad=1.e-9, max_cycle=120, newton=True, qfield=None):
    """Unrestricted stationary determinants starting from different spin axes.

    Use a common spatial MINAO guess scaled to the collinear occupations
    along each input direction. Defaults to x, y, z. The orientations are
    free to relax. Returns all solutions, energies, axes and the lowest
    member. A finite scan does not establish stability or global optimality.
    """
    if axes is None:
        axes = np.eye(3)
    axes = np.asarray([fixed._vector(axis, 'spin axis') for axis in axes])
    if not len(axes) or np.any(np.linalg.norm(axes, axis=1) < 1.e-12):
        raise ValueError('give at least one nonzero spin axis')
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    options = _setup(mol, False, light_speed, gpu, max_memory, field, origin,
                     conv_tol, conv_tol_grad, max_cycle, newton, qfield)
    m = options['system'].mol
    if not m.spin:
        raise ValueError('spin axis scans require a nonzero spin')
    total = scf.uhf.UHF(m).get_init_guess(key='minao').sum(axis=0)
    norm = np.einsum('ij,ji', total, m.intor_symmetric('int1e_ovlp'))
    if not norm > 1.e-10:
        raise ValueError('MINAO could not generate a nonempty spinor guess')
    sigma = -1j*eri.quaternion(np)[1:]
    results = []
    for axis in axes:
        spin = m.nelectron*np.eye(2)+m.spin*np.einsum('x,xij->ij', axis, sigma)
        dm0 = np.kron(.5*spin, total/norm)
        results.append(_kernel(dm0=dm0, **options))
    energies = np.array([x.e_tot for x in results])
    return dict(axes=axes, energies=energies, states=tuple(results),
                lowest=results[int(np.argmin(energies))])

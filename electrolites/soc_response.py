"""First-order spin-orbit response of restricted TDA and TDHF/TDDFT states.

moments(triplets) gives the singlet-triplet transition dipoles, strengths
and radiative lifetimes from the residue of the quadratic response
function, without a sum over states. mix(singlets, triplets) builds the
state interaction from response matrix elements of X and Y.
open_shell(td) treats spin-pure UHF/UKS TDA states of one multiplicity.
multiplets(mf, ...) combines highest-weight spin-conserving and spin-flip sectors.
projected_multiplets(mf, ...) applies exact spin projection before mixing.
See docs/M3_SOC_RESPONSE.md, docs/M3_SOC_MULTIPLETS.md and docs/M3_SOC_PROJECTION.md.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import soc_td, somf
from ._population import array_module, host
from ._soc_multiplets import Multiplets, MultipletSpace, Sector, multiplets, multiplet_space
from ._soc_projection import ProjectedMultiplets, projected_multiplets
from .qdpt import _spin

__all__ = ['Moments', 'OpenShell', 'moments', 'mix', 'open_shell',
           'Multiplets', 'MultipletSpace', 'Sector', 'multiplets', 'multiplet_space',
           'ProjectedMultiplets', 'projected_multiplets']

#: Atomic unit of time in s
_TIME = nist.PLANCK/(2.*np.pi*nist.HARTREE2J)
#: Dimensions through which linear equations use the full matrix first and as a fallback
DENSE_SIZE, DENSE_LIMIT = 200, 4096
#: Iteration limit of the subspace solver
MAX_CYCLE = 60


@dataclass
class Moments:
    """Spin-forbidden moments of one or more triplet roots, atomic units.

    length and velocity have shape (roots, 3 sublevels, 3 directions) and
    hold real factors of i. Sublevel k is the Cartesian component whose
    spin function has no projection on axis k. coupling is the real factor
    of <T_k|H_SO|0>/i. admixture is the metric norm of the singlet part.
    """
    states: tuple
    energies: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    coupling: np.ndarray
    admixture: np.ndarray
    metadata: dict

    def _moment(self, gauge):
        if gauge not in ('length', 'velocity'):
            raise ValueError("gauge must be 'length' or 'velocity'")
        return getattr(self, gauge)

    def strengths(self, gauge='length'):
        """Absorption strength per Cartesian sublevel from the singlet ground state."""
        return 2./3.*self.energies[:, None]*np.sum(self._moment(gauge)**2, axis=2)

    def rates(self, gauge='length'):
        """Spontaneous emission rate in 1/s per Cartesian sublevel, refractive index one."""
        scale = 4./3.*nist.ALPHA**3*self.energies[:, None]**3/_TIME
        return scale*np.sum(self._moment(gauge)**2, axis=2)

    def lifetimes(self, gauge='length'):
        """Radiative lifetime in s with equal sublevel populations."""
        with np.errstate(divide='ignore'):
            return 1./self.rates(gauge).mean(axis=1)


@dataclass
class OpenShell:
    """Spin-orbit states from UHF/UKS TDA roots with a common multiplicity."""
    labels: tuple
    spin_free: np.ndarray
    soc: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    dipoles: np.ndarray
    s2: np.ndarray
    metadata: dict

    @property
    def levels_cm(self):
        return (self.energies-self.energies[0])*nist.HARTREE2WAVENUMBER

    def oscillator_strengths(self, ground=None):
        """Length strengths averaged over the lowest ground levels, by default 2S+1."""
        n = self.metadata['multiplicity'] if ground is None else ground
        gap = self.energies[n:]-self.energies[:n, None]
        return 2./3.*(gap*np.sum(abs(self.dipoles[:, :n, n:])**2, axis=0)).mean(axis=0)


class _Ops:
    """Orbitals, amplitudes and the two spin channels of the response kernel."""

    def __init__(self, td):
        mf = td._scf
        self.td, self.mf = td, mf
        self.mol, occ, self.o = soc_td._reference(mf, solvent=True)
        solvated = getattr(mf, 'with_solvent', None) is not None
        if solvated != (getattr(td, 'with_solvent', None) is not None):
            raise ValueError('the reference and the response must use the same solvent model')
        if solvated and mf.with_solvent.frozen:
            raise NotImplementedError('a frozen reaction field is not supported')
        if hasattr(mf, 'xc'):
            ni = mf._numint
            kind = ni._xc_type(mf.xc)
            if kind not in ('HF', 'LDA', 'GGA') or mf.do_nlc():
                raise NotImplementedError('requires HF, LDA, GGA or their hybrids without VV10')
        self.xp = xp = array_module(mf.mo_coeff)
        order = np.argsort(-occ, kind='stable')
        self.c = mf.mo_coeff[:, order]
        self.e = xp.asarray(mf.mo_energy)[order]
        self.v = len(occ)-self.o
        self.gap = self.e[self.o:, None]-self.e[:self.o]
        self._kernel = {}

    def ao(self, a):
        """AO operator to the ordered MO basis."""
        return self.c.T @ self.xp.asarray(a) @ self.c

    def kernel(self, d, triplet, static=False):
        """MO potential of an MO density that multiplies 1 or a Pauli matrix."""
        key = bool(triplet), bool(static)
        if key not in self._kernel:
            source = self.mf if static and not triplet else self.td
            self._kernel[key] = source.gen_response(
                singlet=None if static and not triplet else not triplet, hermi=0)
        dm = self.c @ d @ self.c.T
        shape = dm.shape
        dm = dm.reshape(-1, *shape[-2:])
        # The restricted response functions expect the spin-summed density.
        v = self.xp.asarray(self._kernel[key](2.*dm)).reshape(shape)
        return self.c.T @ v @ self.c

    def full(self, x, y):
        """Place virtual-occupied x and occupied-virtual y (stored as v,o) in MO blocks."""
        o, n = self.o, self.o+self.v
        rho = self.xp.zeros(x.shape[:-2]+(n, n))
        rho[..., o:, :o] = x
        rho[..., :o, o:] = y.swapaxes(-1, -2)
        return rho

    def hessian(self, x, y, triplet, tda):
        """Apply [[A, B], [B, A]], or A alone."""
        o = self.o
        v = self.kernel(self.full(x, y), triplet)
        hx = self.gap*x+v[..., o:, :o]
        hy = y*0. if tda else self.gap*y+v[..., :o, o:].swapaxes(-1, -2)
        return hx, hy

    def relax(self, h, sign, tol, omega=0.):
        """Occupied-virtual rotation generated by a one-electron operator.

        sign=+1 marks a real antisymmetric spatial matrix that multiplies
        i sigma/2 and sign=-1 a real symmetric spin-free matrix. The static
        rotation is anti-Hermitian. At a frequency omega both blocks are
        independent. Returns the rotation and the diagonal Fock blocks.
        """
        o, nv = self.o, self.v
        triplet = sign > 0
        static = omega == 0.

        def rotation(p, q):
            u = self.xp.zeros(p.shape[:-2]+(o+nv,)*2)
            u[..., o:, :o] = p
            u[..., :o, o:] = sign*q.swapaxes(-1, -2)
            return u

        def potential(p, q):
            # [U, D0] for the occupied projector D0.
            d = rotation(p, q)
            d[..., :o, o:] *= -1.
            return self.kernel(d, triplet, static=True)

        def action(w):
            p, q = (w, w) if static else (w[..., :nv, :], w[..., nv:, :])
            v = potential(p, q)
            top = (self.gap-omega)*p+v[..., o:, :o]
            if static:
                return top
            low = (self.gap+omega)*q-sign*v[..., :o, o:].swapaxes(-1, -2)
            return self.xp.concatenate((top, low), axis=-2)

        rhs, diag = -h[..., o:, :o], self.gap
        if not static:
            rhs = self.xp.concatenate((rhs, sign*h[..., :o, o:].swapaxes(-1, -2)), axis=-2)
            diag = self.xp.concatenate((self.gap-omega, self.gap+omega))
        w = _solve(action, rhs, diag, tol)
        p, q = (w, w) if static else (w[..., :nv, :], w[..., nv:, :])
        return rotation(p, q), _diagonal(h+potential(p, q), o)

    def first(self, rho, u, f, bracket, spin_in, spin_out, tda, direct=None):
        """First-order change of the response matrix applied to rho.

        bracket=-1 (commutator) applies when the Pauli matrices of the
        operator and rho are equal or one of them is absent. bracket=+1
        (anticommutator) applies when their product is i epsilon sigma.
        spin_in and spin_out select the triplet kernel. u=None neglects
        the relaxation of the orbitals.
        """
        o = self.o
        out = f @ rho+bracket*(rho @ f)
        x, y = out[..., o:, :o], out[..., :o, o:]
        if u is not None:
            v = self.kernel(u @ rho+bracket*(rho @ u), spin_out)
            w = self.kernel(rho, spin_in)
            v = v-(u @ w+bracket*(w @ u))
            x, y = x+v[..., o:, :o], y-v[..., :o, o:]
        if direct is not None:
            x = x+direct[..., o:, :o]
            y = y-direct[..., :o, o:]
        # The metric reverses the sign of the occupied-virtual block.
        y = -y.swapaxes(-1, -2)
        return x, (y*0. if tda else y)


def _diagonal(f, o):
    """Keep the occupied-occupied and virtual-virtual blocks."""
    f = f.copy()
    f[..., o:, :o] = 0.
    f[..., :o, o:] = 0.
    return f


def _solve(action, rhs, diag, tol):
    """Solve a linear system by preconditioned Krylov iteration or with the full matrix.

    The full matrix serves small systems and indefinite systems for which
    the iteration misses the residual tolerance.
    """
    xp = array_module(rhs)
    shape = rhs.shape[1:]
    n = int(np.prod(shape))
    b = rhs.reshape(-1, n)
    if not bool(b.any()):
        return xp.zeros_like(rhs)
    limit = .5*tol*max(1., float(abs(b).max()))

    def residual(x):
        return float(abs(b-action(x.reshape(rhs.shape)).reshape(-1, n)).max())

    err = np.inf
    if n > DENSE_SIZE:
        d = xp.broadcast_to(diag, shape).reshape(n).copy()
        d[abs(d) < .05] = .05
        basis, image = xp.zeros((0, n)), xp.zeros((0, n))
        r = b
        x = xp.zeros_like(b)
        # Minimize the residual in a space grown by preconditioned residuals.
        for _ in range(MAX_CYCLE):
            active = abs(r).max(axis=1) > limit
            if not bool(active.any()) or len(basis) == n:
                break
            new = r[active]/d
            # Symmetry can make one Cartesian source identically zero or
            # linearly dependent on the others. Do not fill its place with
            # an arbitrary column of a rank-deficient QR decomposition.
            new /= xp.linalg.norm(new, axis=1)[:, None]
            for _ in range(2):
                new -= (new @ basis.T) @ basis
            _, singular, vh = xp.linalg.svd(new, full_matrices=False)
            new = vh[singular > 1.e-12][:n-len(basis)]
            if not len(new):
                break
            basis = xp.vstack((basis, new))
            image = xp.vstack((image, action(new.reshape(-1, *shape)).reshape(-1, n)))
            q, t = xp.linalg.qr(image.T)
            try:
                coef = xp.linalg.solve(t, q.T @ b.T).T
            except np.linalg.LinAlgError:
                break
            x = coef @ basis
            r = b-coef @ image
            err = float(abs(r).max())
            if not np.isfinite(err) or err <= limit:
                break
        err = .5*residual(x)
    if not err <= limit and n <= DENSE_LIMIT:
        eye = xp.eye(n)
        a = xp.vstack([action(eye[i:i+64].reshape(-1, *shape)).reshape(-1, n)
                       for i in range(0, n, 64)])
        x = xp.linalg.solve(a.T, b.T).T
        err = .5*residual(x)
    if not err <= limit:
        raise RuntimeError(f'linear response residual {err:.1e} exceeds {limit:.1e}')
    return x.reshape(rhs.shape)


def _amplitudes(td, ops):
    """Spin-adapted X and Y as (root, virtual, occupied), normalized to X^2-Y^2=1."""
    e, _, p, tda = soc_td._read(td, ops.o, ops.v, ops.xp)
    if p.dtype.kind == 'c':
        raise NotImplementedError('real X,Y amplitudes are required')
    x = ops.xp.stack([ops.xp.asarray(a) for a, _ in td.xy])*np.sqrt(2.)
    return e, x.transpose(0, 2, 1), (p-x).transpose(0, 2, 1), tda


def _bp_field(mol, d, channel):
    """Full two-electron Breit-Pauli response to a real AO transition density.

    The channel is the spin of the input and output densities. The three
    returned matrices omit i for st and ts. For tt the additional factor
    i epsilon_klm from the Pauli product is handled by the spin assembly.
    A general transition density is neither symmetric nor spin-summed.
    """
    from pyscf import lib
    from pyscf.scf import _vhf

    args = (np.ascontiguousarray(d, dtype=np.float64), 3, mol._atm, mol._bas, mol._env)
    op = mol._add_suffix('int2e_p1vxp1')
    exchange = ('jk->s1il', 'li->s1kj')
    if channel == 'tt':
        k1, k2 = _vhf.direct_mapdm(op, 'a4ij', exchange, *args)
        return .5*somf.BP_PREFACTOR*(k1-k2)
    # The differentiated electron is the first electron in J, the
    # second in R. R vanishes on a symmetric closed-shell density.
    scripts = ('lk->s2ij', 'ji->s2kl') + exchange
    j, r, k1, k2 = _vhf.direct_mapdm(op, 'a4ij', scripts, *args)
    for k in range(3):
        lib.hermi_triu(j[k], hermi=2, inplace=True)
        lib.hermi_triu(r[k], hermi=1, inplace=True)
    coulomb = 2*j+r if channel == 'ts' else j+2*r
    return somf.BP_PREFACTOR*(coulomb-1.5*(k1+k2))


def _bp_mo(ops, rho, channel):
    """Host direct AO contraction, reference-device MO transforms."""
    return ops.ao(_bp_field(ops.mol, host(ops.c @ rho @ ops.c.T), channel))


def _bp_velocity(field, r, o, xp):
    """Two-body part of [H_SO, r] beyond the frozen mean field.

    Pair interchange moves the kernel from [r,D] to the transition
    density. The occupied block of the spatial D is the identity.
    """
    return xp.einsum('kia,cai->kc', field[:, :o, o:], r[:, o:, :o]) - xp.einsum(
        'kai,cia->kc', field[:, o:, :o], r[:, :o, o:])


def _spin_orbit(ops, method, auxbasis, somf_device, zeff):
    if method == 'breit-pauli':
        if hasattr(ops.mf, 'xc') or _solvent(ops.td) or ops.mol.has_ecp():
            raise NotImplementedError('full Breit-Pauli response needs all-electron RHF in vacuum')
        method = 'exact'
    if method not in somf.PRESETS:
        raise ValueError('unknown SOMF method')
    device = somf.resolve_device(ops.mol, somf_device) if method == 'exact' else 'cpu'
    dm = host(ops.mf.make_rdm1())
    return somf.somf_integrals(ops.mol, dm, method, auxbasis, device=device, zeff=zeff), device


def _origin(mol, origin):
    if origin is None:
        return np.average(mol.atom_coords(), axis=0, weights=mol.atom_mass_list(isotope_avg=True))
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must be a finite Cartesian vector in bohr')
    return origin


def _trace(op, rho):
    """Tr(op rho) for stacks of operators and densities."""
    return array_module(rho).einsum('cpq,...qp->...c', op, rho)


def _positive(val, name):
    if not isinstance(val, Real) or isinstance(val, bool) or not np.isfinite(val) or val <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _triplet(td):
    if getattr(td, 'singlet', None) is None or td.singlet:
        raise ValueError('expected restricted triplet roots')


def moments(triplets, states=None, *, method='exact', auxbasis='def2-universal-jfit', zeff=None,
            somf_device='auto', origin=None, tol=1e-9, max_admixture=.1):
    """Spin-forbidden S0-T moments by first-order response to the SOC operator.

    triplets is a converged restricted triplet TDA, TDHF or TDDFT object,
    optionally with an equilibrium or nonequilibrium PySCF solvent. states
    are one-based roots, by default all. The moments include relaxation of
    the reference, the kernel response and all singlet states of the
    orbital space. A singlet close to the triplet makes the perturbation
    expansion invalid. The call stops if the metric norm of the singlet
    admixture of a sublevel exceeds max_admixture. Use mix there.

    For all-electron RHF in vacuum, method='breit-pauli' includes the
    explicit two-electron SOC derivative of the response matrix and the
    velocity commutator. 'exact' uses fixed exact-integral SOMF instead.
    """
    _triplet(triplets)
    ops = _Ops(triplets)
    xp = ops.xp
    e, x, y, tda = _amplitudes(triplets, ops)
    states = tuple(range(1, len(e)+1)) if states is None else tuple(np.atleast_1d(states).tolist())
    if (not states or any(not isinstance(i, Integral) or isinstance(i, bool)
                          or not 1 <= i <= len(e) for i in states)
            or len(set(states)) != len(states)):
        raise ValueError('select distinct computed one-based triplet roots')
    _positive(tol, 'tol')
    _positive(max_admixture, 'max_admixture')
    zao, device = _spin_orbit(ops, method, auxbasis, somf_device, zeff)
    mol = ops.mol
    with mol.with_common_orig(_origin(mol, origin)):
        rao = mol.intor_symmetric('int1e_r', comp=3)
    # <mu|nabla nu> from the derivative of the bra by partial integration.
    nabla = -mol.intor('int1e_ipovlp', comp=3)
    # Commutator [z/2, r] with a resolution of the identity in the AO basis.
    sinv = np.linalg.inv(mol.intor_symmetric('int1e_ovlp'))
    comm = np.einsum('kpq,qr,crs->kcps', zao, sinv, rao, optimize=True)
    comm = .5*(comm+comm.transpose(0, 1, 3, 2))
    z, r, p = (ops.ao(a) for a in (zao, rao, nabla))
    comm = ops.c.T @ xp.asarray(comm) @ ops.c
    o = ops.o
    u, f = ops.relax(.5*z, 1, tol)

    shape = len(states), 3, 3
    length, velocity = np.zeros(shape), np.zeros(shape)
    coupling, admixture = np.zeros(shape[:2]), np.zeros(shape[:2])
    for n, state in enumerate(states):
        w, xt, yt = float(e[state-1]), x[state-1], y[state-1]
        rho = ops.full(xt, yt)[None]
        # Equal Pauli matrices of the triplet and the operator give the unit matrix.
        field = _bp_mo(ops, rho[0], 'ts') if method == 'breit-pauli' else None
        gx, gy = ops.first(rho, u, f, -1, True, False, tda, field)
        if tda:
            def action(a):
                return ops.hessian(a, a*0., False, True)[0]-w*a
            sx, sy = _solve(action, -gx, ops.gap-w, tol), xp.zeros_like(gx)
        else:
            def action(a):
                hx, hy = ops.hessian(a[..., :ops.v, :], a[..., ops.v:, :], False, False)
                return xp.concatenate((hx-w*a[..., :ops.v, :], hy+w*a[..., ops.v:, :]), axis=-2)
            s = _solve(action, -xp.concatenate((gx, gy), axis=-2),
                       xp.concatenate((ops.gap-w, ops.gap+w)), tol)
            sx, sy = s[:, :ops.v], s[:, ops.v:]
        admixture[n] = host(xp.sum(sx**2, axis=(1, 2))-xp.sum(sy**2, axis=(1, 2)))
        if np.max(abs(admixture[n])) > max_admixture:
            raise ValueError(f'triplet {state} mixes strongly with a nearby singlet, use mix')
        d = ops.full(sx, sy)+u @ rho-rho @ u
        length[n] = -np.sqrt(2.)*host(_trace(r, d))
        vel = _trace(p, d)
        # The spin-orbit part of the velocity operator acts on the spin-free state.
        so = xp.einsum('kcpq,qp->kc', comm, rho[0])
        if field is not None:
            so += _bp_velocity(field, r, o, xp)
        velocity[n] = -np.sqrt(2.)/w*host(vel-so)
        coupling[n] = host(xp.einsum('kai,ai->k', z[:, o:, :o], xt-yt))/np.sqrt(2.)
    meta = dict(method=method, tda=tda, somf_device=device,
                backend='cpu' if xp is np else 'gpu', solvent=_solvent(triplets))
    return Moments(states, e[np.asarray(states)-1], length, velocity, coupling, admixture, meta)


def _solvent(td):
    obj = getattr(td, 'with_solvent', None)
    if obj is None:
        return None
    return 'equilibrium' if obj.equilibrium_solvation else 'nonequilibrium'


def _elements(ops, left, right, u, f, bracket, spin_in, spin_out, tda, direct=None):
    """Contract the first-order response matrix with two sets of eigenvectors."""
    es = ops.xp.einsum
    out = []
    for i, (a, b) in enumerate(zip(*right)):
        field = None if direct is None else direct[i]
        gx, gy = ops.first(ops.full(a, b)[None], u, f, bracket, spin_in, spin_out, tda, field)
        out.append(es('nai,cai->cn', left[0], gx)+es('nai,cai->cn', left[1], gy))
    return ops.xp.stack(out, axis=2)


def _hermitian(a, sign):
    """Average equivalent elements after checking their symmetry."""
    b = sign*a.swapaxes(1, 2)
    if float(abs(a-b).max()) > 1e-6*max(1e-3, float(abs(a).max())):
        raise RuntimeError('the first-order response matrix is not Hermitian, tighten the response roots')
    return .5*(a+b)


def mix(singlets, triplets, *, coupling='response', dipoles=None, method='exact',
        auxbasis='def2-universal-jfit', zeff=None, somf_device='auto', origin=None, tol=1e-9):
    """State interaction of the reference, singlets and triplets with X and Y.

    coupling='response' takes the reference-triplet elements from the
    linear response residue and the elements between excited states from
    the first-order change of the response matrix with static relaxation
    of the reference. 'residue' relaxes the reference at the difference
    of the two excitation energies, which gives the double residue of the
    quadratic response function. It needs Hartree-Fock in vacuum.
    'unrelaxed' keeps X and Y but neglects relaxation.
    'projected' is the unit-norm X+Y model of soc_td with its response
    dipoles. It also accepts solvated references here.
    method='breit-pauli' includes the two-electron response on an RHF
    reference in vacuum for all couplings except 'projected'.

    dipoles='relaxed' uses the same theory for the electric dipoles between
    excited states and needs a Hartree-Fock reference. 'unrelaxed' is the
    alternative and the default for DFT. Returns a soc_td.Spectrum.
    """
    _positive(tol, 'tol')
    if coupling not in ('response', 'residue', 'unrelaxed', 'projected'):
        raise ValueError("coupling must be 'response', 'residue', 'unrelaxed' or 'projected'")
    if method == 'breit-pauli' and coupling == 'projected':
        raise ValueError('projected X+Y needs a one-body SOMF operator')
    if singlets._scf is not triplets._scf or not singlets.singlet:
        raise ValueError('give singlets and triplets from one common SCF object, in that order')
    _triplet(triplets)
    if _solvent(singlets) != _solvent(triplets):
        raise ValueError('singlets and triplets must use the same solvent response')
    ops = _Ops(singlets)
    hf = not hasattr(ops.mf, 'xc')
    if dipoles is None:
        dipoles = 'relaxed' if hf and coupling in ('response', 'residue') else 'unrelaxed'
    if dipoles not in ('relaxed', 'unrelaxed'):
        raise ValueError("dipoles must be 'relaxed' or 'unrelaxed'")
    if coupling == 'residue' and not hf:
        raise NotImplementedError('double residues need third functional derivatives in DFT')
    if coupling == 'residue' and _solvent(singlets):
        raise NotImplementedError('double residues are available in vacuum only')
    if dipoles == 'relaxed' and (not hf or coupling == 'projected'):
        raise NotImplementedError('relaxed excited-state dipoles need Hartree-Fock response elements')
    xp, o = ops.xp, ops.o
    es, xs, ys, tda = _amplitudes(singlets, ops)
    et, xt, yt, tda_t = _amplitudes(triplets, ops)
    if tda != tda_t:
        raise ValueError('singlet and triplet response types must agree')
    zao, device = _spin_orbit(ops, method, auxbasis, somf_device, zeff)
    with ops.mol.with_common_orig(_origin(ops.mol, origin)):
        rao = ops.mol.intor_symmetric('int1e_r', comp=3)
    z, r = ops.ao(zao), ops.ao(rao)
    meta = dict(coupling=coupling, dipoles=dipoles, method=method, tda=tda, somf_device=device,
                backend='cpu' if xp is np else 'gpu', solvent=_solvent(singlets))
    if coupling == 'projected':
        s, t = (a.transpose(0, 2, 1) for a in (xs+ys, xt+yt))
        unit = [a/xp.linalg.norm(a.reshape(len(a), -1), axis=1)[:, None, None] for a in (s, t)]
        out = soc_td._assemble(es, et, *unit, s, z, r, xp, response_triplets=None if tda else t)
        out.metadata.update(meta)
        return out

    def elements(h, sign, relaxed, left, right, bracket, spin_in, spin_out):
        spins = bracket, spin_in, spin_out, tda
        (el, xl, yl), (er, xr, yr) = left, right
        direct = None
        if method == 'breit-pauli' and sign > 0:
            channel = 'tt' if spin_in else 'st'
            direct = [_bp_mo(ops, ops.full(x, y), channel) for x, y in zip(xr, yr)]
        if not relaxed or coupling != 'residue':
            u, f = ops.relax(h, sign, tol) if relaxed else (None, _diagonal(h, o))
            return _elements(ops, (xl, yl), (xr, yr), u, f, *spins, direct=direct)
        out = xp.zeros((3, len(el), len(er)))
        for i, j in np.ndindex(len(el), len(er)):
            u, f = ops.relax(h, sign, tol, float(el[i]-er[j]))
            pair = (xl[i:i+1], yl[i:i+1]), (xr[j:j+1], yr[j:j+1])
            term = None if direct is None else direct[j:j+1]
            out[:, i, j] = _elements(ops, *pair, u, f, *spins, direct=term)[:, 0, 0]
        return out

    sing, trip = (es, xs, ys), (et, xt, yt)
    relaxed = coupling != 'unrelaxed'
    ts = elements(.5*z, 1, relaxed, trip, sing, -1, False, True)
    tt = _hermitian(elements(.5*z, 1, relaxed, trip, trip, 1, True, True), -1)
    ground = xp.einsum('cai,nai->cn', z[:, o:, :o], xt-yt)/np.sqrt(2.)
    so = host(soc_td._spin_matrix(xp.concatenate((ground[:, :, None], ts), axis=2), tt, xp))

    relaxed = dipoles == 'relaxed'
    n, k = len(so), len(es)+1
    mu = xp.zeros((3, n, n))
    mu[:, 1:k, 0] = -np.sqrt(2.)*xp.einsum('cai,nai->cn', r[:, o:, :o], xs+ys)
    mu[:, 0, 1:k] = mu[:, 1:k, 0]
    mu[:, 1:k, 1:k] = -_hermitian(elements(r, -1, relaxed, sing, sing, -1, False, False), 1)
    mu[:, k:, k:] = -xp.kron(
        _hermitian(elements(r, -1, relaxed, trip, trip, -1, True, True), 1), xp.eye(3))
    levels, labels = soc_td._basis(es, et)
    e, c = np.linalg.eigh(np.diag(levels)+so)
    return soc_td.Spectrum(labels, levels, so, e, c, c.conj().T @ host(mu) @ c, meta)


def open_shell(td, states=None, *, method='exact', auxbasis='def2-universal-jfit', zeff=None,
               somf_device='auto', s2_tol=.05, root_tol=1e-5):
    """Mix spin-pure UHF/UKS TDA states of the reference multiplicity.

    The spin-conserving elements at M=S fix every element within one
    multiplicity by the Wigner-Eckart theorem. That holds only for spin
    eigenfunctions. The call stops if the reference or a selected root
    deviates from S(S+1) by more than s2_tol. Select roots by one-based
    states. Couplings to other multiplicities are not included.
    """
    from . import _utd

    _positive(s2_tol, 's2_tol')
    _positive(root_tol, 'root_tol')
    nelec, _, tda = _utd.reference(td)
    if not tda:
        raise NotImplementedError('S^2 of full response states is undefined here, use TDA')
    mol, mf = td.mol, td._scf
    if mol.spin < 1:
        raise ValueError('use the restricted functions for a singlet reference')
    data = _utd.read(td, tda, root_tol)
    spin = mol.spin/2.
    s2 = _utd.spin_square(mf, data)
    roots = (np.arange(1, len(data.energy)+1) if states is None
             else np.atleast_1d(np.asarray(states)))
    if (roots.dtype.kind not in 'iu' or roots.ndim != 1 or not len(roots)
            or len(set(roots.tolist())) != len(roots)
            or roots.min() < 1 or roots.max() > len(data.energy)):
        raise ValueError('select distinct computed one-based roots')
    values = np.r_[s2['reference_s2'], np.asarray(s2['s2'])[roots-1]]
    error = abs(values-spin*(spin+1.))
    if error.max() > s2_tol:
        bad = [int(np.r_[0, roots][i]) for i in np.flatnonzero(error > s2_tol)]
        raise ValueError(f'spin contamination above {s2_tol} in states {bad} (0 is the reference). '
                         'Select other roots or use a spin-adapted method such as rocis_soc')
    xp = array_module(mf.mo_coeff[0])
    if method not in somf.PRESETS:
        raise ValueError('unknown SOMF method')
    dm = host(mf.make_rdm1()).sum(axis=0)
    device = somf.resolve_device(mol, somf_device) if method == 'exact' else 'cpu'
    zao = xp.asarray(somf.somf_integrals(mol, dm, method, auxbasis, device=device, zeff=zeff))
    with mol.with_common_orig(_origin(mol, None)):
        rao = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    n = len(roots)+1
    g, mu = xp.zeros((3, n, n)), xp.zeros((3, n, n))
    for ch, c, o, factor in zip(data.channels, mf.mo_coeff, nelec, (.5, -.5)):
        x = ch.unit[roots-1]
        z, r = c.T @ zao @ c, c.T @ rao @ c
        for out, op, scale, sign in ((g, z, factor, -1.), (mu, r, -1., 1.)):
            row = scale*xp.einsum('nia,cai->cn', x, op[:, o:, :o])
            out[:, 1:, 0] += row
            out[:, 0, 1:] += sign*row
            out[:, 1:, 1:] += scale*soc_td._bilinear(x, x, op, -1., xp)
    m = int(mol.spin)+1
    spins = _spin(spin)
    so = 1j*np.einsum('cij,cab->iajb', host(g), spins).reshape(n*m, n*m)/spin
    levels = np.r_[0., data.energy[roots-1]].repeat(m)
    labels = tuple((int(i), spin, spin-k) for i in np.r_[0, roots] for k in range(m))
    e, c = np.linalg.eigh(np.diag(levels)+so)
    dip = c.conj().T @ np.kron(host(mu), np.eye(m)) @ c
    return OpenShell(labels, levels, so, e, c, dip, values,
                     dict(method=method, multiplicity=m, somf_device=device,
                          backend='cpu' if xp is np else 'gpu'))

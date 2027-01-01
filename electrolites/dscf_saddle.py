"""Delta-SCF excited states as saddle points of the SCF energy.

``saddle_order`` counts the negative eigenvalues of the electronic Hessian of
an SCF solution. ``gmf`` converges to a saddle point of a chosen order by
generalized mode following. ``freeze`` minimizes the energy with the orbitals
of the excitation fixed, and ``freeze_and_release`` continues from there
without constraints. ``excite`` starts any of these from a ground state.

    from electrolites import dscf_saddle
    r = dscf_saddle.excite(mf, [('a', 7, 8)], method='freeze-gmf')
    r['converged'], r['order'], r['eigenvalues'], r['omega_ev']

Real RHF, UHF, RKS and UKS orbitals, PySCF or GPU4PySCF. The Hessian products
are those of ``trah``. See docs/M3_DSCF_SADDLE_POINTS.md.
"""
from numbers import Integral, Real

import numpy as np
from pyscf.data.nist import HARTREE2EV

from . import trah
from ._population import array_module, host
from .scf_recovery import strict_builds

__all__ = ['METHODS', 'aufbau_changes', 'estimate_order', 'excite', 'freeze',
           'freeze_and_release', 'gmf', 'saddle_order']

METHODS = ('gmf', 'freeze-gmf', 'freeze-newton', 'newton', 'imom')
ESTIMATES = ('orbital', 'hessian')
#: eigenvalues of d2E/dx2 within this distance from zero (Eh) are counted as flat
FLAT = 1e-4
_MODE_TOL = 1e-2     # residual of the followed modes of d2E/dx2, as in the papers and ORCA
_ORDER_TOL = 1e-4    # residual of the eigenvalues that determine the order
_NOISE = .05         # random part of the start vectors, for modes of any symmetry


# ------------------------------------------------------------------ input
def _model(mf, mo_coeff=None, mo_occ=None, frozen=None):
    trah._check(mf)
    if mf.istype('ROHF'):
        raise ValueError('restricted open-shell references are not supported; use UHF or UKS')
    if (mo_coeff is None) != (mo_occ is None):
        raise ValueError('give mo_coeff with mo_occ')
    if mo_coeff is None:
        mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
        if mo_coeff is None:
            raise ValueError('the SCF object has no orbitals')
    return trah._Model(mf, mo_coeff, mo_occ, frozen)


def _order(order, size):
    if isinstance(order, bool) or not isinstance(order, Integral) or not 0 <= order <= size:
        raise ValueError(f'the saddle point order must be an integer in 0..{size}')
    return int(order)


def _positive(**values):
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < np.inf:
            raise ValueError(f'{name} must be positive and finite')


def aufbau_changes(mo_energy, mo_occ):
    """Orbitals whose occupation differs from the aufbau occupation with the
    same number of electrons: one list (restricted) or a pair of lists."""
    e, occ = np.atleast_2d(host(mo_energy)), np.atleast_2d(host(mo_occ))
    out = []
    for x, n in zip(e, occ):
        lowest = np.zeros(len(x), bool)
        lowest[np.argsort(x, kind='stable')[:int(np.sum(n > 0))]] = True
        out.append([int(k) for k in np.flatnonzero(lowest != (n > 0))])
    return tuple(out) if np.ndim(mo_occ) == 2 else out[0]


# ------------------------------------------------------- Hessian eigenvalues
class _Modes(trah._Space):
    """Trial space that resolves the lowest modes and takes saddle point steps."""

    def start(self, count, rng):
        self.add(self.seed(count, rng, _NOISE))

    def lowest_pairs(self, count, tol, limit):
        """Lowest ``count`` eigenvalues of d2E/dx2 and their residual norms."""
        count = min(count, self.point.model.size)
        while True:
            w, y, hy = self.ritz(count)
            r = hy - self.xp.asarray(w)[:, None]*y
            norm = 2*host(self.xp.linalg.norm(r, axis=1))
            need = norm > tol
            # The sign of an eigenvalue has to be certain if the order is asked for.
            if tol <= _ORDER_TOL:
                need |= (norm > 1e-7) & (abs(2*w - trah.UNSTABLE) <= norm)
            if (len(w) == count and not need.any()) or len(self.v) >= limit:
                return 2*w, norm
            new = [self.precondition(r[k], w[k]) for k in np.flatnonzero(need)]
            if len(w) < count:
                new.append(self.xp.asarray(np.random.default_rng(len(self.v)).normal(
                    size=self.point.model.size)))
            if not self.add(self.xp.stack(new)):
                return 2*w, norm

    def order(self, guess, rng):
        """Number of negative eigenvalues. Returns (order, eigenvalues, residuals,
        resolved). At least one eigenvalue above the threshold is converged, and
        the result must survive new random vectors."""
        size, found = self.point.model.size, None
        count = min(max(guess, 0)+3, size)
        for _ in range(20):
            w, r = self.lowest_pairs(count, _ORDER_TOL, max(120, 12*count))
            n = int(np.sum(w < trah.UNSTABLE))
            if n == len(w) < size:
                count = min(n+3, size)
                self.start(count, rng)
                continue
            if found == n or len(self.v) == size:
                break
            found = n
            x = self.xp.asarray(rng.normal(size=(3, size)))
            self.add(x/self.xp.maximum(abs(self.diagonal), trah._FLOOR))
        resolved = bool((n < len(w) or n == size) and np.all(
            (r <= _ORDER_TOL) & ((r <= 1e-7) | (abs(w-trah.UNSTABLE) > r))))
        return n, w, r, resolved

    def saddle_step(self, n, radius, tol, limit):
        """Step that maximizes the quadratic model along the lowest n modes and
        minimizes it along all others within |x| <= radius.

        In the basis of the Ritz vectors u_i the gradient and the eigenvalues
        change sign for i < n, which is the modified gradient g - 2 sum_i
        u_i (u_i.g). The rest is the restricted step of a minimization.
        Returns the step, the predicted energy change and the sum of the
        absolute changes of all modes.
        """
        while True:
            h, g = self.reduced()
            w, u = np.linalg.eigh(.5*(h+h.T))
            b, sign = u.T @ g, np.where(np.arange(len(w)) < n, -1., 1.)
            z, mu = trah._restricted_step(np.diag(sign*w), sign*b, radius)
            c = self.xp.asarray(u @ z)
            x = c @ self.v
            r = self.point.g + c @ self.hv - mu*(self.xp.asarray(u @ (sign*z)) @ self.v)
            if (float(self.xp.linalg.norm(r)) <= tol or len(self.v) >= limit
                    or not self.add(self.precondition(r, 0.)[None])):
                part = 2*(b*z + .5*w*z*z)
                return x, float(part.sum()), float(abs(part).sum())


def _report(order, w, r, resolved):
    return dict(order=order if resolved else None, eigenvalues=w.tolist(), residuals=r.tolist(),
                resolved=resolved, flat=int(np.sum(abs(w) < FLAT)))


def saddle_order(mf, mo_coeff=None, mo_occ=None, *, seed=0):
    """Saddle point order of an SCF solution: the number of eigenvalues of the
    internal orbital Hessian d2E/dx2 below -1e-5 Eh.

    Returns a dict with order, the lowest eigenvalues (all negative ones and at
    least one more) with their residual norms in Eh, flat (number of them
    within 1e-4 Eh of zero), gradient_norm and resolved. order is None if the
    sign of an eigenvalue is not certain. The order is a property of a
    stationary point, so gradient_norm should be small.
    """
    with strict_builds(mf):
        model = _model(mf, mo_coeff, mo_occ)
        point = trah._Point(model, model.start)
        point.canonical()
        return dict(_report(*_full_order(point, np.random.default_rng(seed))),
                    gradient_norm=point.norm)


def _full_order(point, rng):
    if point.model.size == 0:
        return 0, np.zeros(0), np.zeros(0), True
    space = _Modes(point, None)
    guess = int((space.diagonal < 0).sum())
    space.start(guess+4, rng)
    return space.order(guess, rng)


def _inversions(energy, occ):
    """Pairs of an occupied orbital above a virtual one."""
    return sum(int(np.sum(e[o > 0][:, None] > e[o == 0])) for e, o in zip(energy, occ))


def _estimate(point, method, rng):
    """Order from the Fock matrix or the Hessian of this determinant."""
    if method == 'hessian':
        n, _, _, resolved = _full_order(point, rng)
        if not resolved:
            raise RuntimeError('the negative eigenvalues of the Hessian are not resolved')
        return n
    return _inversions([host(f.diagonal()) for f in point.fock], point.model.occ_host)


def estimate_order(mf, mo_coeff=None, mo_occ=None, method='orbital', *, mo_energy=None, seed=0):
    """Estimate of the saddle point order from a start determinant.

    'orbital' counts the pairs in which an occupied orbital lies above a
    virtual one, with mo_energy if given, otherwise with the diagonal of the
    Fock matrix of the determinant. 'hessian' counts the negative eigenvalues
    of the Hessian of the determinant.
    """
    if method not in ESTIMATES:
        raise ValueError(f'the estimate must be one of {ESTIMATES}')
    if method == 'orbital' and mo_energy is not None:
        occ = np.atleast_2d(host(mf.mo_occ if mo_occ is None else mo_occ))
        e = np.atleast_2d(host(mo_energy))
        if e.shape != occ.shape:
            raise ValueError('orbital energies and occupations have different shapes')
        return _inversions(e, occ)
    with strict_builds(mf):
        model = _model(mf, mo_coeff, mo_occ)
        return _estimate(trah._Point(model, model.start), method, np.random.default_rng(seed))


# ------------------------------------------------------ generalized mode following
def _follow(model, n, grad_tol, max_cycle, radius, max_radius, max_micro, rng):
    """Trust-region iterations to a stationary point with n negative modes."""
    point = trah._Point(model, model.start)
    point.canonical()
    history, soft, products, kicks = [], None, 0, 0
    out = dict(converged=False, status='cycle limit', order=None, eigenvalues=None,
               residuals=None, resolved=False, flat=None)
    initial, limit = radius, max(max_micro, 12*n)
    floor = max(1e-10, 2e-13*abs(point.energy))
    for _ in range(max_cycle):
        space = _Modes(point, soft)
        space.start(n+3 if soft is None else 1, rng)
        if soft is not None:
            space.add(soft[0][:n+2])
        space.lowest_pairs(n, _MODE_TOL, limit)
        kick = False
        if point.norm < grad_tol:
            report = _report(*space.order(n, rng))
            out.update(report)
            if report['order'] == n:
                out.update(converged=True, status='converged')
                break
            if not report['resolved']:
                out['status'] = 'order not resolved'
                break
            # A stationary point of another order. Leave it along the wrong modes.
            kick, kicks, radius = True, kicks+1, max(radius, .5*initial)
        space.add(space.precondition(point.g, 0.)[None])
        tol = max(point.norm*min(.1, point.norm**.5), .1*grad_tol)
        accepted = False
        while not accepted and radius > 1e-6:
            x, predicted, scale = space.saddle_step(n, radius, tol, len(space.v)+max_micro)
            new = trah._Point(model, model.rotate(point.c, x))
            length = float(model.xp.linalg.norm(x))
            error = abs(new.energy-point.energy-predicted)
            if scale <= floor:             # only rounding noise is left in the energy
                accepted, good = new.norm < point.norm or kick, True
            else:
                accepted, good = error <= .5*scale, error <= .15*scale
            accepted = bool(accepted and np.isfinite(new.energy))
            history.append(dict(energy=new.energy, gradient=new.norm, step=length,
                                predicted=predicted, scale=scale, accepted=accepted, kick=kick))
            if not accepted:
                radius = .35*length
            elif not good and error > .25*scale:
                radius = .5*length
            elif good and length > .9*radius:
                radius = min(2*radius, max_radius)
        products += space.products
        if not accepted:
            out['status'] = 'no acceptable step'
            break
        w, y, _ = space.ritz(min(n+12, len(space.v)))
        turn = new.canonical()
        point, soft = new, (model.turn(y, turn), w)
    out.update(target=n, e_tot=point.energy, gradient_norm=point.norm, kicks=kicks,
               cycles=sum(h['accepted'] for h in history), fock_builds=1+len(history),
               products=products, history=history)
    return point, out


def gmf(mf, mo_coeff=None, mo_occ=None, order=None, *, estimate='orbital', mo_energy=None,
        conv_tol_grad=1e-6, max_cycle=100, radius=.2, max_radius=.5, max_micro=40, seed=0):
    """Generalized mode following to a saddle point of the given order.

    mo_coeff and mo_occ are the start determinant; the occupation numbers
    stay fixed. Without order it is estimated (see estimate_order). Returns a
    dict with converged, status, target, the order found with eigenvalues and
    residuals, e_tot, gradient_norm and history. mf gets the last orbitals.
    converged is true only if the gradient norm is below conv_tol_grad and the
    order of the solution is the target.
    """
    _positive(conv_tol_grad=conv_tol_grad, radius=radius, max_radius=max_radius)
    for name, value in dict(max_cycle=max_cycle, max_micro=max_micro).items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if radius > max_radius:
        raise ValueError('radius must not exceed max_radius')
    if order is None:
        order = estimate_order(mf, mo_coeff, mo_occ, estimate, mo_energy=mo_energy, seed=seed)
    with strict_builds(mf):
        model = _model(mf, mo_coeff, mo_occ)
        order = _order(order, model.size)
        point, out = _follow(model, order, conv_tol_grad, max_cycle, radius, max_radius,
                             max_micro, np.random.default_rng(seed))
    trah._finish(model, point, out['converged'])
    return out


# ------------------------------------------------------------ freeze and release
def freeze(mf, mo_coeff, mo_occ, frozen, *, conv_tol_grad=1e-4, max_cycle=50, seed=0):
    """Minimize the energy with the frozen orbitals fixed (one list, or a pair of
    lists for alpha and beta). Returns the result of trah; mf gets the orbitals
    in the order of mo_coeff. The constrained solution is a start for a saddle
    point search and not a stationary point, so mf.converged is False.
    """
    _positive(conv_tol_grad=conv_tol_grad)
    with strict_builds(mf):
        model = _model(mf, mo_coeff, mo_occ, frozen)
        # Without noise the minimization keeps the symmetry of the start.
        out = trah._minimise(model, 1e-8, conv_tol_grad, max_cycle, 32, .4, 1., 3, 0.,
                             np.random.default_rng(seed), False, 3, None)
    mf.converged = False
    return out


def freeze_and_release(mf, mo_coeff, mo_occ, frozen=None, *, release='gmf', order=None,
                       estimate='hessian', mo_energy=None, conv_tol_grad=1e-6, max_cycle=100,
                       seed=0, **options):
    """Constrained minimization followed by a search without constraints.

    frozen defaults to the orbitals whose occupation is not aufbau with the
    energies mo_energy. release='gmf' continues with generalized mode
    following, for which the order is estimated from the constrained solution
    unless it is given. release='newton' takes Newton steps to the next
    stationary point of any order. The result has the entries of gmf and
    frozen, e_frozen and freeze_converged. options go to gmf.
    """
    if release not in ('gmf', 'newton'):
        raise ValueError("release must be 'gmf' or 'newton'")
    if frozen is None:
        if mo_energy is None:
            raise ValueError('give frozen or the orbital energies mo_energy of the start')
        frozen = aufbau_changes(mo_energy, mo_occ)
    first = freeze(mf, mo_coeff, mo_occ, frozen, seed=seed)
    start = mf.mo_coeff, mf.mo_occ
    if release == 'gmf':
        out = gmf(mf, *start, order, estimate=estimate, conv_tol_grad=conv_tol_grad,
                  max_cycle=max_cycle, seed=seed, **options)
    else:
        if order is not None or options:
            raise ValueError("release='newton' takes no order and no options of gmf")
        out = _newton(mf, *start, conv_tol_grad, max_cycle, seed)
    out.update(frozen=frozen, e_frozen=first['e_tot'], freeze_converged=first['converged'])
    return out


def _newton(mf, mo, occ, conv_tol_grad, max_cycle, seed=0):
    """MINRES Newton steps of auto_dscf and the order of the solution."""
    from . import auto_dscf
    auto_dscf._newton_dscf(mf, mo, occ, conv_tol_grad, max_cycle)
    if not mf.converged:
        return dict(converged=False, status='not converged', target=None, order=None,
                    eigenvalues=None, residuals=None, resolved=False, flat=None, e_tot=None,
                    gradient_norm=None)
    return _examined(mf, seed)


def _examined(mf, seed=0):
    return dict(saddle_order(mf, seed=seed), converged=True, status='converged', target=None,
                e_tot=float(mf.e_tot))


# --------------------------------------------------------------- excitations
def excite(mf, excitations, method='freeze-gmf', *, order=None, estimate=None,
           conv_tol_grad=1e-6, max_cycle=100, seed=0):
    """Excited SCF solution from a converged ground state.

    excitations are (spin, i, a) with spin 'a', 'b', 0 or 1 and zero-based
    orbitals. They give an unrestricted determinant. For a closed-shell
    reference (i, a) moves both electrons and the solution is restricted.

    method: 'gmf', 'freeze-gmf', 'freeze-newton', 'newton' or 'imom'. order is
    the target of mode following. Without it the order is estimated at the
    start of the mode following. estimate is 'orbital', the default of 'gmf'
    with the ground-state energies, or 'hessian', the default of 'freeze-gmf'.

    Returns the dict of gmf or freeze_and_release with mf (the SCF object of
    the solution), omega_ev and overlap_ground, the determinant overlap
    with the ground state. Without convergence omega_ev is None.
    """
    from . import auto_dscf
    from . import nonorthogonal as no
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if estimate not in (None, *ESTIMATES):
        raise ValueError(f'the estimate must be one of {ESTIMATES}')
    if order is not None and not method.endswith('gmf'):
        raise ValueError('order is for mode following only')
    if not getattr(mf, 'converged', False):
        raise ValueError('converge the ground state first')
    excitations = list(excitations)
    sizes = {len(x) for x in excitations}
    closed = np.ndim(mf.mo_occ) == 1
    if sizes == {2} and closed:
        if method == 'imom':
            raise ValueError("method 'imom' needs (spin, i, a)")
        new, mo, occ, energy = mf.copy(), mf.mo_coeff, host(mf.mo_occ).copy(), host(mf.mo_energy)
        for i, a in excitations:
            _move(occ, i, a, 2)
        work = None
    elif sizes == {3}:
        work = auto_dscf._Determinants(mf, conv_tol=1e-10, conv_tol_grad=conv_tol_grad,
                                       max_cycle=max_cycle, level_shift=0.)
        mo, occ = work.mo, work.occ.astype(float)
        energy = host(mf.mo_energy)
        energy = np.stack([energy]*2) if closed else energy
        for s, i, a in excitations:
            if s not in ('a', 'b', 0, 1):
                raise ValueError("the spin must be 'a', 'b', 0 or 1")
            _move(occ[{'a': 0, 'b': 1}.get(s, s)], i, a, 1)
        new = work.empty(occ)
    else:
        raise ValueError('excitations must be (spin, i, a), or (i, a) for a closed shell')
    if method == 'imom':
        new = work.imom(occ)
        out = _examined(new, seed) if new.converged else dict(
            converged=False, status='not converged', order=None, e_tot=None)
    else:
        out = solve(new, mo, occ, energy, method, order=order, estimate=estimate,
                    conv_tol_grad=conv_tol_grad, max_cycle=max_cycle, seed=seed)
    out.update(mf=new, omega_ev=None, overlap_ground=None)
    if out['converged']:
        out['omega_ev'] = (out['e_tot']-float(mf.e_tot))*HARTREE2EV
        out['overlap_ground'] = float(abs(no.pair_density(no.from_scf(mf), no.from_scf(new))[0]))
    return out


def _move(occ, i, a, n):
    for k in (i, a):
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < len(occ):
            raise ValueError('orbitals are zero-based integers')
    if occ[i] != n or occ[a] != 0:
        raise ValueError(f'({i}, {a}) is not an occupied-virtual pair')
    occ[i], occ[a] = 0, n


def solve(mf, mo, occ, energy, method, *, order=None, estimate=None, conv_tol_grad=1e-6,
          max_cycle=100, seed=0):
    """Run one of METHODS except 'imom' from orbitals with the energies energy."""
    options = dict(conv_tol_grad=conv_tol_grad, max_cycle=max_cycle, seed=seed)
    occ = array_module(mo).asarray(occ)
    if method == 'newton':
        return _newton(mf, mo, occ, conv_tol_grad, max_cycle, seed)
    if method == 'gmf':
        return gmf(mf, mo, occ, order, estimate=estimate or 'orbital', mo_energy=energy, **options)
    return freeze_and_release(mf, mo, occ, mo_energy=energy, release=method.split('-')[1],
                              order=order, estimate=estimate or 'hessian', **options)

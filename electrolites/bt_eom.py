"""Full neutral EOM-CCSD on back-transformed closed-shell PNO amplitudes.

The reference T is held fixed. The right operator is the CC residual
Jacobian, including when that residual is nonzero. The left singlet action
and the optional unrelaxed transition moments use its exact metric adjoint.
See docs/M3_LOCAL_STEOM.md.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np
from pyscf.cc import ccsd, ccsd_lambda, ccsd_rdm, eom_rccsd
from scipy.linalg import eig
from scipy.sparse.linalg import LinearOperator, gmres

from . import cvs, local_eom as le, steom
from ._local_ee_davidson import lowest
from ._population import host
from .ueom_dyson import _pair

__all__ = ['kernel', 'Roots', 'Absorption']


@dataclass(frozen=True)
class Absorption:
    """Singlet length-gauge transitions at fixed T, spin summed.

    left and lam are packed like the right vectors, paired with the
    spin-adapted metric. dm_0k and dm_k0 use active MO indices [p,q]
    for the operator a_q^+ a_p. Dipoles include the electronic minus sign.
    """
    left: np.ndarray
    left_residual: np.ndarray
    lam: np.ndarray
    lambda_residual: float
    singles_residual: float
    r0: np.ndarray
    dm_0k: np.ndarray
    dm_k0: np.ndarray
    mu_0k: np.ndarray
    mu_k0: np.ndarray
    f: np.ndarray


@dataclass(frozen=True)
class Roots:
    """EE energies in Eh relative to the energy of the reconstructed T."""
    e_reference: float
    energies: np.ndarray
    triplet: bool
    right: np.ndarray
    residuals: np.ndarray
    singles_weight: np.ndarray
    absorption: Absorption | None

    @property
    def total_energies(self):
        return self.e_reference + self.energies


def _left_cpu(cc, eris):
    """Adjoint of the singlet Jacobian in Lambda coordinates."""
    t, u = cc.t1, cc.t2
    o = len(t)
    eps = eris.mo_energy
    d = eps[:o, None] - eps[None, o:] - cc.level_shift
    if np.any(abs(d) < 1e-12):
        raise ValueError('singular occupied-virtual energy denominator')
    z = d*(cc.update_amps(t, u, eris)[0] - t)
    h = ccsd_lambda.make_intermediates(cc, t, u, eris)
    den = ccsd.amplitudes_to_vector(d, d[:, None, :, None] + d[None, :, None, :])

    def update(row):
        x, y = ccsd.vector_to_amplitudes(row, sum(t.shape), o)
        v, w = ccsd_lambda.update_lambda(cc, t, u, x, y, eris, h)
        out = den*(ccsd.amplitudes_to_vector(v, w) - row)
        # The conventional Lambda action assumes the CC singles equation.
        # Remove the metric adjoint of the disconnected R1 Z1 contribution.
        out[:t.size] -= np.einsum('ijab,jb->ia', 2*y-y.swapaxes(2, 3), z).ravel()
        return out

    source = update(np.zeros_like(den))

    def action(rows):
        return np.array([update(x) for x in rows]) - source
    return action, source, np.linalg.norm(z)


def _singles_gpu(h):
    """Full <i^a|exp(-T) H exp(T)|0> without a vvvv contraction."""
    from .eom_gpu import _ein
    t, u = h.t1, h.t2
    z = h._foo_fov_fvv()[1] + t @ h.make_Lvv().T - h.make_Loo().T @ t
    f = h.cc_Fov()
    theta = 2*u - u.swapaxes(2, 3)
    z += _ein('kc,ikac->ia', f, theta) + t @ f.T @ t
    z += 2*_ein('kcai,kc->ia', h.ovvo, t) - _ein('kiac,kc->ia', h.oovv, t)
    z += _ein('kdac,ikcd->ia', h.ovvv, theta)
    z -= _ein('lcki,klac->ia', h.ovoo, theta)
    return z


def _left_gpu(cc):
    import cupy as cp
    from . import ccsd_lambda_gpu as lg, eom_gpu as eg
    h = eg._Imds(cc)
    z = _singles_gpu(h)
    h = lg.make_intermediates(h)
    c1, c2 = lg._lambda_const(h, cc)
    source = eg._pack_singlet(c1[None], c2[None])[0]

    def action(rows):
        out = []
        for start in range(0, len(rows), eg._EE_BLK):
            v = cp.asarray(np.asarray(rows[start:start+eg._EE_BLK]))
            l1, l2 = eg._unpack_singlet(v, h.nocc, h.nvir)
            x, y = lg.lambda_linear(h, cc, l1, l2)
            x -= eg._ein('nijab,jb->nia', 2*l2-l2.swapaxes(3, 4), z)
            out.append(eg._pack_singlet(x, y))
        return cp.asnumpy(cp.vstack(out))
    return action, cp.asnumpy(source), float(cp.linalg.norm(z))


class _Identity:
    compress = expand = staticmethod(lambda x: x)


def _solve(action, diag, cc, nroots, method, tol, max_cycle, max_space):
    n = len(diag)
    if method == 'davidson' or (method == 'auto' and n > 64):
        # Lowest diagonal guesses alone can miss a disconnected symmetry
        # sector. Keep extra Ritz roots and low single-excitation directions.
        want = min(n, nroots+2)
        if min(n, max(max_space, 7*want))*n*8*4 > cc.max_memory*1e6:
            # Preserve PySCF's out-of-core Krylov option for long EE vectors.
            e, rows = le._davidson(action, _Identity, diag, want, tol,
                                   max_cycle, max_space, cc.max_memory, cc.t1.size)
            e, rows = e[:nroots], rows[:nroots]
        else:
            e, rows = lowest(action, diag, nroots, tol*.5, max_cycle, cc.max_memory,
                             cc.t1.size, max_space)
    else:
        if 8*n*n > cc.max_memory*1e6/8:
            raise MemoryError('use method="davidson" for this EE dimension')
        a = np.empty((n, n))
        for i in range(0, n, 8):
            b = min(8, n-i)
            a[:, i:i+b] = np.asarray(action(np.eye(b, n, k=i))).T
        w, v = eig(a)
        p = np.argsort(w.real)[:nroots]
        e, rows = w[p], v[:, p].T
    if np.max(abs(e.imag)) > 1e-10 or np.max(abs(rows.imag)) > 1e-8:
        raise RuntimeError('complex neutral EOM root')
    idx = np.argsort(e.real)
    return e.real[idx], le._unit(rows.real[idx])


def _residuals(action, e, rows, tol):
    r = np.asarray(action(rows))-e[:, None]*rows
    norm = le._norm(r)/le._norm(rows)
    if not np.all(norm <= tol):
        raise RuntimeError(f'EE residuals {norm} exceed {tol:g}')
    return norm


def _weights(eom, rows, triplet):
    weights = []
    for row in rows:
        r, d = eom.vector_to_amplitudes(row)
        aa, ab = d if triplet else (d-d.swapaxes(2, 3), d)
        s = 2*np.vdot(r, r)
        weights.append(s/(s + np.vdot(ab, ab) + .5*np.vdot(aa, aa)))
    return np.array(weights)


def _lambda(action, source, diag, tol, max_cycle, *, guess=None):
    n = len(diag)
    inv = 1./np.where(abs(diag) > 1e-6, diag, 1.)

    def mv(z):
        return action([z])[0]

    a = LinearOperator((n, n), matvec=mv, dtype=float)
    m = LinearOperator((n, n), matvec=lambda x: x*inv, dtype=float)
    x, info = gmres(a, -source, M=m, x0=guess, atol=tol*.25, rtol=0., restart=30,
                    maxiter=max_cycle, callback_type='legacy', callback=lambda r: None)
    err = np.linalg.norm(mv(x)+source)
    if info or not err <= tol:
        raise RuntimeError(f'fixed-T Lambda residual {err:g} exceeds tolerance')
    return x, err


def _moments(cc, e, right, left, lam):
    """Unrelaxed CCSD moments by exact polarization of the one-body density."""
    t, u = map(host, (cc.t1, cc.t2))
    unpack = partial(ccsd.vector_to_amplitudes, nmo=sum(t.shape), nocc=len(t))
    l1, l2 = unpack(lam)
    dual = cvs._singlet_dual(right, *t.shape)
    r0 = -dual @ lam

    def gamma(*args):
        oo, ov, vo, vv = ccsd_rdm._gamma1_intermediates(cc, *args)
        return 2*np.block([[oo, ov], [vo, vv]])

    baseline = gamma(t, u, np.zeros_like(t), np.zeros_like(u))
    forward, reverse = [], []
    for r, x, c in zip(right, left, r0):
        v, w = unpack(r)
        z = np.einsum('ijab,jb->ia', 2*l2-l2.swapaxes(2, 3), v)
        # At most quadratic in T. The odd part along R is the derivative.
        dg = .5*(gamma(t+v, u+w, l1, l2)-gamma(t-v, u-w, l1, l2))
        forward.append(dg + gamma(t, u, z+c*l1, c*l2) - baseline)
        reverse.append(gamma(t, u, *unpack(x)) - baseline)
    a, b = np.stack(forward), np.stack(reverse)
    mo = host(cc.mo_coeff)[:, le._mask(cc)]
    dip = -mo.T @ cc.mol.intor_symmetric('int1e_r', comp=3) @ mo
    p, q = (np.einsum('xpq,kqp->kx', dip, dm) for dm in (a, b))
    f = (2./3)*e*np.einsum('kx,kx->k', p, q)
    return r0, a, b, p, q, f


def _kernel(cc, e_reference, nroots, triplet, moments, method, tol, max_cycle, max_space):
    gpu = steom._gpu(cc)
    provider = eom_rccsd
    if gpu:
        from . import eom_gpu as provider
    eom = (provider.EOMEETriplet if triplet else provider.EOMEESinglet)(cc)
    size = eom.vector_size()
    ov = cc.t1.size
    if nroots > size - (ov if triplet else 0):
        raise ValueError('nroots exceeds EE dimension')
    eris = None if gpu else cc.ao2mo()
    imds = eom.make_imds(eris)
    diag = eom.get_diag(imds) if gpu else eom_rccsd.eeccsd_diag(eom, imds)[int(triplet)]
    action, diag = eom.gen_matvec(imds, diag)
    if triplet:
        # PySCF's antisymmetric ab block packs the diagonal as well.
        # Remove its null coordinates from both the guesses and the solve.
        k = np.arange(ov)
        keep = np.ones(size, dtype=bool)
        keep[size-ov*(ov+1)//2 + k*(k+3)//2] = False
        full = action

        def lift(rows):
            out = np.zeros((len(rows), size))
            out[:, keep] = rows
            return out

        def action(rows):
            return np.asarray(full(lift(rows)))[:, keep]

        diag = diag[keep]
    args = (diag, cc, nroots, method, tol, max_cycle, max_space)
    energies, right = _solve(action, *args)
    if triplet:
        right, action = lift(right), full
    res = _residuals(action, energies, right, tol)
    del action, imds
    props = None
    if moments:
        adj, source, z = _left_gpu(cc) if gpu else _left_cpu(cc, eris)
        el, x = _solve(adj, *args)
        dual = cvs._singlet_dual(right, *cc.t1.shape)
        left = _pair(energies, dual, el, x)
        lres = _residuals(adj, energies, left, tol)
        lam, err = _lambda(adj, source, diag, min(tol, 1e-9), max_cycle)
        props = Absorption(left, lres, lam, err, z, *_moments(cc, energies, right, left, lam))
    weights = _weights(eom, right, triplet)
    return Roots(e_reference, energies, triplet, right, res, weights, props)


def kernel(reference, nroots=1, *, triplet=False, properties=False, method='auto',
           tol=1e-8, max_cycle=100, max_space=30):
    """Solve bt-PNO-EE-EOM-CCSD on a local_eom.BackTransformed.

    Request singlet transition moments with properties='fixed_t'. All
    singles and doubles are used in EE. Ground-state DLPNO corrections
    are excluded from total_energies. Uses host Davidson and either
    host or device sigma contractions. Dense mode is for small systems.
    """
    if not isinstance(reference, le.BackTransformed):
        raise TypeError('use local_eom.back_transform on a restricted DLPNO reference')
    steom._check_cc(reference.cc, fixed_t=True)
    for n, name in ((nroots, 'nroots'), (max_cycle, 'max_cycle')):
        le._integer(n, name)
    le._integer(max_space, 'max_space', 2)
    if not isinstance(triplet, bool) or (properties is not False and properties != 'fixed_t'):
        raise ValueError("use a boolean triplet and properties=False or 'fixed_t'")
    if triplet and properties:
        raise ValueError('only singlet absorption is supported')
    if method not in ('auto', 'dense', 'davidson') or not np.isfinite(tol) or tol <= 0:
        raise ValueError('invalid method or tolerance')
    run = partial(_kernel, reference.cc, reference.e_reference, nroots, triplet,
                  properties, method, tol, max_cycle, max_space)
    if steom._gpu(reference.cc):
        from .eom_gpu import _on_pool
        run = _on_pool(run)
    return run()

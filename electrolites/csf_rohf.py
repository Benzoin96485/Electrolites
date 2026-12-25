"""ROHF for one configuration state function with any spin coupling (CSF-ROHF).

A CSF is written as the signs of its genealogical (Yamanouchi-Kotani) path:
'+++' couples three electrons to a quartet, '++--' two pairs of parallel
electrons to a singlet.  Its energy needs only the expectation values of
s_t.s_u, so the orbitals follow from ``rohf_variants.average_scf`` with one
open shell for each run of equal signs.  See docs/M1_CSF_ROHF.md.
"""
from fractions import Fraction
from itertools import combinations, groupby

import numpy as np

from pyscf.fci import cistring

from . import trah
from ._population import array_module, host, real_array
from .rohf_variants import _mean_field, _with_closed, average_scf
from .rohf_variants import coupling as _open_coupling
from .scf_recovery import strict_builds

__all__ = ['spin_correlation', 'coupling', 'ci_vector', 'fragment_orbitals', 'scf', 'stability', 'gradient']


def _signs(csf):
    """Signs of the singly occupied orbitals and the full pattern (2 and 0 allowed)."""
    key = {'+': 1, '-': -1, '2': 2, '0': 0}
    if isinstance(csf, str):
        csf = [key.get(x) for x in csf.replace(' ', '')]
    full = list(csf)
    if any(isinstance(x, (bool, str)) or x not in (1, -1, 2, 0) for x in full):
        raise ValueError("a CSF is a string of '+', '-', '2', '0' or a list of 1, -1, 2, 0")
    signs = [int(x) for x in full if x in (1, -1)]
    if not signs or min(np.cumsum(signs)) < 0:
        raise ValueError('a CSF needs open orbitals and a spin that never becomes negative')
    return signs, [int(x) for x in full]


def spin_correlation(csf):
    r"""Expectation values of s_t.s_u, exact up to the final conversion.

    Electron u couples to the spin T of the electrons before it.  Inside this
    multiplet s_t is proportional to T, so
    <s_t.s_u> = <s_t.T><T.s_u>/T(T+1), and later electrons do not change it.
    """
    signs = _signs(csf)[0]
    n = len(signs)
    out = [[Fraction(3, 4)]*n for _ in range(n)]
    with_total = []                                         # <s_t.T> for all t before u
    spin = Fraction(0)
    for u, sign in enumerate(signs):
        new = spin+Fraction(sign, 2)
        dot = (new*(new+1)-spin*(spin+1)-Fraction(3, 4))/2  # <T.s_u>
        for t in range(u):
            out[t][u] = out[u][t] = with_total[t]*dot/(spin*(spin+1)) if spin else Fraction(0)
        with_total = [x+out[t][u] for t, x in enumerate(with_total)]+[dot+Fraction(3, 4)]
        spin = new
    return np.array(out, dtype=float)


def coupling(csf):
    """Open shells and the matrices (A, B) for ``rohf_variants.coupling``.

    B = 2(1 - <E_tu E_ut>) = 1 + 4 <s_t.s_u> between two shells.  All pairs of
    two runs of equal signs have the same value, because each run is coupled
    to its highest spin.
    """
    signs = _signs(csf)[0]
    size = [len(list(g)) for _, g in groupby(signs)]
    first = np.cumsum([0, *size[:-1]])
    b = 1+4*spin_correlation(signs)[np.ix_(first, first)]
    np.fill_diagonal(b, 2.)
    return [(k, k) for k in size], (np.ones_like(b), b)


def ci_vector(csf):
    """The CSF with M = S in the determinants of ``pyscf.fci`` (one orbital per
    electron), as products of Clebsch-Gordan coefficients."""
    signs = _signs(csf)[0]
    n, twice = len(signs), sum(signs)
    na = (n+twice)//2
    ci = np.zeros((cistring.num_strings(n, na), cistring.num_strings(n, n-na)))
    for up in combinations(range(n), na):
        coeff, swaps, nbeta, spin, m = 1., 0, 0, 0, 0       # spin and m are doubled
        for t, sign in enumerate(signs):
            s = 1 if t in up else -1
            m += s
            if sign > 0:
                coeff *= np.sqrt(max(spin+1+s*m, 0)/(2*(spin+1)))
            else:
                coeff *= -s*np.sqrt(max(spin+1-s*m, 0)/(2*(spin+1)))
            spin += sign
            if s > 0:
                swaps += nbeta
            else:
                nbeta += 1
        a = sum(1 << t for t in up)
        ci[cistring.str2addr(n, na, a),
           cistring.str2addr(n, n-na, (1 << n)-1-a)] = coeff*(-1)**swaps
    return ci


def fragment_orbitals(mf, fragments):
    """Starting orbitals from a high-spin ROHF with localized open orbitals.

    ``fragments`` lists (atoms, orbitals) in the order of the CSF.  Each entry
    takes the combinations of the remaining open orbitals with the largest
    Loewdin population on its atoms.
    """
    _mean_field(mf)
    xp = array_module(mf.mo_coeff)
    occ = host(mf.mo_occ)
    if mf.mo_coeff.ndim != 2 or not np.isin(occ, (0, 1, 2)).all():
        raise ValueError('requires a high-spin ROHF reference')
    if sum(k for _, k in fragments) != (occ == 1).sum():
        raise ValueError('the fragments must contain all open orbitals')
    c = mf.mo_coeff[:, xp.asarray(np.argsort(-occ, kind='stable'))]
    lo, hi = int((occ == 2).sum()), int((occ > 0).sum())
    e, u = xp.linalg.eigh(xp.asarray(mf.get_ovlp()))
    root = (u*xp.sqrt(e)) @ u.T
    slices = mf.mol.aoslice_by_atom()[:, 2:]
    rest, out = c[:, lo:hi], []
    for atoms, k in fragments:
        ao = np.concatenate([np.arange(*slices[i]) for i in np.atleast_1d(atoms)])
        x = (root @ rest)[xp.asarray(ao)]
        u = xp.linalg.eigh(x.T @ x)[1][:, ::-1]
        out.append(rest @ u[:, :k])
        rest = rest @ u[:, k:]
    return xp.hstack([c[:, :lo], *out, c[:, hi:]])


def scf(mf, csf, *, mo_coeff=None, update='rotate', conv_tol_grad=1.e-6, max_cycle=200, **kwargs):
    """Optimize the orbitals of one CSF.

    ``mf`` supplies the integrals (PySCF or GPU4PySCF, exact or density
    fitted) and the starting orbitals unless ``mo_coeff`` is given: closed,
    then the orbitals of ``csf`` in its order, then virtual.  Signs 2 and 0
    in ``csf`` mark orbitals of this window that are moved to the closed and
    virtual space.  The result depends on which orbitals start in which
    shell.  Other arguments are those of ``rohf_variants.average_scf``.

    ``update='rotate'`` goes to the nearest stationary point, which can be a
    saddle point (see ``stability``).  ``update='trah'`` minimizes the energy
    and leaves saddle points; ``trah`` then has its iteration data.

    Adds to its result ``csf``, ``spin`` (S), ``spin_correlation`` and
    ``spin_population`` (unpaired spin of every open orbital at M = S).
    """
    signs, full = _signs(csf)
    c = mf.mo_coeff if mo_coeff is None else mo_coeff
    if c is None or c.ndim != 2:
        raise ValueError('restricted starting orbitals are required')
    closed = mf.mol.nelectron-len(signs)
    if closed < 0 or closed % 2 or closed//2 < full.count(2):
        raise ValueError('the CSF does not fit the number of electrons')
    if len(full) > len(signs):
        start = closed//2-full.count(2)
        window = [start+i for k in (2, None, 0) for i, x in enumerate(full)
                  if (abs(x) == 1 if k is None else x == k)]
        order = [*range(start), *window, *range(start+len(full), c.shape[1])]
        c = c[:, array_module(c).asarray(order)]
    shells, vectors = coupling(signs)
    extra = {}
    if update == 'trah':
        _hartree_fock(mf)
        c, extra['trah'] = _descend(mf, c, shells, vectors, closed//2, conv_tol_grad, max_cycle)
        update = 'rotate'                                   # only collects the results
    r = average_scf(mf, shells, vectors, mo_coeff=c, update=update, conv_tol_grad=conv_tol_grad,
                    max_cycle=max_cycle, **kwargs)
    corr, spin = spin_correlation(signs), .5*sum(signs)
    return dict(r, **extra, csf=''.join('+' if x > 0 else '-' for x in signs), spin=spin,
                spin_correlation=corr,
                spin_population=2*corr.sum(axis=1)/(spin+1) if spin else np.zeros(len(signs)))


def _hartree_fock(mf):
    _mean_field(mf)
    if hasattr(mf, 'xc'):
        raise NotImplementedError('defined for Hartree-Fock only')


def _operators(mf, result):
    """Shell densities and operators F_I = n_I h + sum_J (a J_J - b K_J) in the AO basis."""
    _hartree_fock(mf)
    xp = array_module(result['mo_coeff'])
    c = real_array(xp, result['mo_coeff'], 'orbitals')
    n, a, b = (xp.asarray(result[k]) for k in ('occupation', 'a', 'b'))
    dm = xp.stack([c[:, p] @ c[:, p].T for p in result['shells'][:len(n)]])
    return xp, c, n, dm, n[:, None, None]*xp.asarray(mf.get_hcore())+_field(xp, mf, dm, a, b)


def _field(xp, mf, dm, a, b):
    vj, vk = (xp.asarray(x) for x in mf.get_jk(mf.mol, dm, hermi=1))
    return xp.einsum('ab,bpq->apq', a, vj)-xp.einsum('ab,bpq->apq', b, vk)


class _Shells:
    """The energy of ``average_scf`` in the form that ``trah`` expects of a mean field."""

    def __init__(self, mf, blocks, n, a, b, xp):
        self.source, self.mol, self.xp = mf, mf.mol, xp
        self.blocks, self.n, self.a, self.b = blocks, *(xp.asarray(x) for x in (n, a, b))

    def make_rdm1(self, c, _):
        return self.xp.stack([c[:, p] @ c[:, p].T for p in self.blocks])

    def get_veff(self, _, dm):
        return _field(self.xp, self.source, dm, self.a, self.b)

    def energy_tot(self, dm, h, v):
        return (self.xp.einsum('a,apq,pq->', self.n, dm, h)+.5*self.xp.einsum('apq,apq->', dm, v)
                +self.source.energy_nuc())

    def get_fock(self, h, _s, v, _dm):
        f = self.n[:, None, None]*h+v
        return f if len(f) > 1 else f[0]


class _ShellModel(trah._Model):
    """Rotations between shells, with one density and operator for each shell."""

    def __init__(self, mf, c, result):
        xp = self.xp = array_module(c)
        n = result['occupation']
        blocks = result['shells'][:len(n)]
        self.mf = _Shells(mf, blocks, n, result['a'], result['b'], xp)
        self.rohf, self.nset, self.nmo, self.start = False, 1, c.shape[1], [c]
        label = np.zeros((1, self.nmo))                     # distinct for every shell
        for k, p in enumerate(blocks):
            label[0, p] = len(n)-k
        self.occ_host, self.occ = label, [xp.asarray(label[0])]
        self.channels = [(0, xp.asarray((label[0] == len(n)-k)*1.)) for k in range(len(n))]
        self.h1e, self.s1e = xp.asarray(mf.get_hcore()), xp.asarray(mf.get_ovlp())
        self.free, self.constrained = np.ones((1, self.nmo), bool), False
        p, q = np.nonzero(label[0][:, None] < label[0])
        self.pairs, self.sizes, self.size = [(xp.asarray(p), xp.asarray(q))], [len(p)], len(p)

    def response(self, c):
        m = self.mf

        def apply(dm):
            v = [_field(self.xp, m.source, dm[:, k], m.a, m.b) for k in range(dm.shape[1])]
            return self.xp.stack(v, axis=1)
        return apply


def stability(mf, result, *, nroots=3, tol=1.e-5, max_space=200):
    """Lowest eigenvalues (Hartree) of the orbital Hessian d2E/dX2 of ``scf`` or
    ``average_scf`` for real rotations exp(X) between different shells.

    Returns ``eigenvalues``, their ``residuals`` and ``stable``: False for a
    saddle point, None if the lowest value is not resolved.
    """
    if result['grad'] > 1.e-4:
        raise ValueError('converge the orbitals first')
    _hartree_fock(mf)
    model = _ShellModel(mf, result['mo_coeff'], result)
    space = trah._Space(trah._Point(model, model.start), None)
    space.add(space.seed(2*nroots+2, np.random.default_rng(0), 1.e-2))
    w, r, resolved = space.lowest(nroots, tol, max_space)
    return dict(eigenvalues=w, residuals=r,
                stable=bool(w[0] >= trah.UNSTABLE) if resolved else None)


def _descend(mf, c, shells, vectors, closed, conv_tol_grad, max_cycle):
    """Trust-region minimization with ``trah``; every step lowers the energy."""
    n, a, b = _with_closed(closed, *_open_coupling(shells, vectors))
    edge = np.cumsum([0, *([closed] if closed else []), *(k for k, _ in shells)])
    blocks = [slice(int(i), int(j)) for i, j in zip(edge, edge[1:])]
    model = _ShellModel(mf, c, dict(occupation=n, a=a, b=b, shells=blocks))
    with strict_builds(mf):
        out = trah._minimise(model, 1.e-10, .25*conv_tol_grad, max_cycle, 32, .4, 1., 3, 1.e-2,
                             np.random.default_rng(0), True, 3, None)
    if not out['converged']:
        raise RuntimeError(f"CSF-ROHF minimization stopped: {out['status']}")
    return model.mf.mo_coeff, out


# ---------------------------------------------------------------- gradient
def _two_electron_cpu(mf, dm, a, b):
    if hasattr(mf, 'with_df') and mf.with_df:
        from pyscf.df.grad import rhf as grad
    else:
        from pyscf.grad import rhf as grad
    g = grad.Gradients(mf)
    vj, vk = g.get_jk(mf.mol, dm)
    v = np.einsum('ab,bxpq->axpq', a, vj)-np.einsum('ab,bxpq->axpq', b, vk)
    de = np.array([2*np.einsum('axpq,apq->x', v[:, :, i:j], dm[:, i:j])
                   for i, j in mf.mol.aoslice_by_atom()[:, 2:]])
    if hasattr(vj, 'aux'):
        de += np.einsum('ab,abix->ix', a, vj.aux)-np.einsum('ab,abix->ix', b, vk.aux)
    return de


def _two_electron_gpu(g, dm, a, b):
    """Diagonal quadratic forms, one J or K derivative per nonzero eigenvalue."""
    import cupy as cp
    de = np.zeros((g.mol.natm, 3))
    for form, factor in ((a, (1., 0.)), (b, (0., 2.))):
        for w, u in _modes(form):
            x = cp.einsum('a,apq->pq', cp.asarray(u), dm)
            de += w*host(g.jk_energy_per_atom(x, j_factor=factor[0], k_factor=factor[1], hermi=1))
    return de


def _modes(form):
    w, u = np.linalg.eigh(form)
    return [(x, y) for x, y in zip(w, u.T) if abs(x) > 1.e-12]


def gradient(mf, result, *, stationarity_tol=1.e-5):
    """Nuclear gradient (Hartree/Bohr) of ``scf`` or ``average_scf``.

    The energy is stationary for fixed coupling coefficients, so only the
    derivative integrals and the energy-weighted density are needed.  ``mf``
    must be the object that gave ``result``.
    """
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('exact or fitted J and K only')
    if result['grad'] > stationarity_tol:
        raise ValueError(f"nonstationary orbitals, gradient {result['grad']:.1e}")
    xp, _, n, dm, f = _operators(mf, result)
    a, b = np.asarray(result['a']), np.asarray(result['b'])
    weighted = dm.sum(axis=0) @ xp.einsum('apq,aqr->pr', f, dm)
    weighted = .5*(weighted+weighted.T)
    total = xp.einsum('a,apq->pq', n, dm)
    if xp is np:
        from pyscf.grad import rhf as grad
        g = grad.Gradients(mf)
        hcore, s1 = g.hcore_generator(mf.mol), g.get_ovlp(mf.mol)
        de = np.array([np.einsum('xpq,pq->x', hcore(k), total)
                       -2*np.einsum('xpq,pq->x', s1[:, i:j], weighted[i:j])
                       for k, (i, j) in enumerate(mf.mol.aoslice_by_atom()[:, 2:])])
        de += _two_electron_cpu(mf, dm, a, b)
    else:
        if getattr(mf, 'with_x2c', None):
            raise NotImplementedError('X2C gradient on the CPU only')
        if hasattr(mf, 'with_df') and mf.with_df:
            from gpu4pyscf.df.grad import rhf as grad
        else:
            from gpu4pyscf.grad import rhf as grad
        g = grad.Gradients(mf)
        de = host(g._hcore_energy(total, weighted))+_two_electron_gpu(g, dm, a, b)
    return de+host(g.grad_nuc(mf.mol))

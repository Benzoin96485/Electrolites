"""ROHF canonicalizations, semicanonical orbitals and averaged open shells.

The ROHF energy fixes the closed, open and virtual subspaces but not the
orbitals inside them.  ``canonicalize`` gives the orbitals and energies of the
published one-matrix Fock operators for a converged high-spin ROHF or ROKS,
``semicanonical`` those of the alpha and beta Fock matrices.  ``average_scf``
optimizes orbitals for the mean energy of an open-shell configuration.
"""
from numbers import Integral

import numpy as np

from pyscf.lib import diis as lib_diis

from ._population import array_module, host, real_array
from .rohf_cis import _spin_focks

__all__ = ['SCHEMES', 'canonicalize', 'semicanonical', 'coupling', 'average_scf']

# (A_cc, B_cc, A_oo, B_oo, A_vv, B_vv): block = A F_alpha + B F_beta.
_FIXED = {
    'guest_saunders': (1/2, 1/2, 1/2, 1/2, 1/2, 1/2),
    'roothaan': (-1/2, 3/2, 1/2, 1/2, 3/2, -1/2),
    'davidson': (1/2, 1/2, 1, 0, 1, 0),
    'binkley_pople_dobosh': (1/2, 1/2, 1, 0, 0, 1),
    'mcweeny_diercksen': (1/3, 2/3, 1/3, 1/3, 2/3, 1/3),
    'faegri_manne': (1/2, 1/2, 1, 0, 1/2, 1/2),
    'euler': (1/2, 1/2, 1/2, 0, 1/2, 1/2),
    'plakhutin_davidson': (0, 1, 1, 0, 1, 0),
}
SCHEMES = (*_FIXED, 'plakhutin_davidson_2')


def _scheme(scheme, nopen):
    """Coefficients by name, or six numbers in the order of ``_FIXED``."""
    if isinstance(scheme, str):
        if scheme == 'plakhutin_davidson_2':
            # nopen = 2S: Koopmans energies of the ions with spin S - 1/2.
            up, down = (nopen+1)/nopen, -1/nopen
            return up, down, 0., 1., down, up
        if scheme not in _FIXED:
            raise ValueError(f'unknown scheme {scheme!r}, use one of {SCHEMES}')
        return _FIXED[scheme]
    out = np.asarray(scheme, dtype=float)
    if out.shape != (6,) or not np.isfinite(out).all():
        raise ValueError('expected (Acc, Bcc, Aoo, Boo, Avv, Bvv)')
    return tuple(out)


def _mean_field(mf):
    if hasattr(mf.mol, 'lattice_vectors'):
        raise NotImplementedError('molecules only')
    if any(getattr(mf, k, None) is not None for k in ('with_solvent', 'mm_mol')):
        raise NotImplementedError('solvent and QM/MM references are not supported')


def _reference(mf, tol):
    _mean_field(mf)
    if not mf.converged:
        raise ValueError('converge the ROHF reference first')
    xp = array_module(mf.mo_coeff)
    occ = host(mf.mo_occ)
    if (mf.mo_coeff.ndim != 2 or mf.mol.spin <= 0 or not np.isin(occ, (0, 1, 2)).all()
            or (occ == 1).sum() != mf.mol.spin or occ.sum() != mf.mol.nelectron):
        raise ValueError('requires a high-spin ROHF/ROKS with occupations 2, 1 and 0')
    order = np.argsort(-occ, kind='stable')
    occ = occ[order]
    c = real_array(xp, mf.mo_coeff, 'orbitals')[:, xp.asarray(order)]
    f, _, residual = _spin_focks(mf, xp, c, occ, tol)
    nd, no = int((occ == 2).sum()), int((occ == 1).sum())
    return xp, c, occ, f, residual, (slice(0, nd), slice(nd, nd+no), slice(nd+no, len(occ)))


def canonicalize(mf, scheme='guest_saunders', *, stationarity_tol=1.e-6):
    """Orbitals and energies of one ROHF Fock operator, at unchanged density.

    ``scheme`` is a name in ``SCHEMES`` or the six numbers (Acc, Bcc, Aoo,
    Boo, Avv, Bvv).  Returns ``mo_coeff``, ``mo_energy``, ``mo_occ`` (ordered
    closed, open, virtual), the diagonals ``mo_energy_alpha`` and
    ``mo_energy_beta``, the AO matrix ``fock``, ``residual`` (largest orbital
    gradient element) and ``aufbau`` (False if the energies are not ordered
    by occupation).
    """
    xp, c, occ, f, residual, blocks = _reference(mf, stationarity_tol)
    coeff = _scheme(scheme, int((occ == 1).sum()))
    # The off-diagonal blocks vanish at convergence for every scheme.
    eff = .5*(f[0]+f[1])
    d, o, v = blocks
    eff[d, o], eff[o, d] = f[1][d, o], f[1][o, d]
    eff[o, v], eff[v, o] = f[0][o, v], f[0][v, o]
    u = xp.zeros_like(eff)
    e = xp.zeros(len(occ))
    for k, s in enumerate(blocks):
        eff[s, s] = coeff[2*k]*f[0][s, s]+coeff[2*k+1]*f[1][s, s]
        if s.stop > s.start:
            e[s], u[s, s] = xp.linalg.eigh(eff[s, s])
    sc = mf.get_ovlp() @ c
    energies = host(e)
    levels = [energies[s] for s in blocks if s.stop > s.start]
    return dict(mo_coeff=c @ u, mo_energy=energies, mo_occ=occ,
                mo_energy_alpha=host(xp.einsum('pi,pq,qi->i', u, f[0], u)),
                mo_energy_beta=host(xp.einsum('pi,pq,qi->i', u, f[1], u)),
                fock=sc @ eff @ sc.T, residual=residual, coefficients=coeff,
                aufbau=all(a.max() <= b.min() for a, b in zip(levels, levels[1:])))


def semicanonical(mf, *, stationarity_tol=1.e-6):
    """Alpha and beta orbitals diagonal in the oo and vv blocks of F_sigma.

    ``mo_coeff``, ``mo_energy`` and ``mo_occ`` have a leading spin index.
    ``fov`` holds the two occupied-virtual blocks (the singles of ROHF-based
    perturbation theory); they are not zero in general.
    """
    xp, c, occ, f, residual, _ = _reference(mf, stationarity_tol)
    n = len(occ)
    mo, energy, fov = [], [], []
    for fs, nocc in zip(f, ((occ > 0).sum(), (occ == 2).sum())):
        u, e = xp.zeros((n, n)), xp.zeros(n)
        for s in (slice(0, int(nocc)), slice(int(nocc), n)):
            if s.stop > s.start:
                e[s], u[s, s] = xp.linalg.eigh(fs[s, s])
        mo.append(c @ u)
        energy.append(host(e))
        fov.append(u[:, :nocc].T @ fs @ u[:, nocc:])
    return dict(mo_coeff=xp.stack(mo), mo_energy=np.asarray(energy), fov=fov,
                mo_occ=np.asarray([occ > 0, occ == 2], dtype=float), residual=residual)


# ------------------------------------------------------- averaged open shells
def _shells(shells):
    out = []
    for shell in shells:
        n, e = shell
        if any(isinstance(k, bool) or not isinstance(k, Integral) for k in (n, e)):
            raise ValueError('shells are pairs of integers (orbitals, electrons)')
        if n < 1 or not 0 < e < 2*n:
            raise ValueError('an open shell needs 0 < electrons < 2*orbitals')
        out.append((int(n), int(e)))
    if not out:
        raise ValueError('at least one open shell is required')
    return out


def coupling(shells, kind='cahf'):
    r"""Occupations and energy coefficients of an averaged configuration.

    For shells A with density D_A = C_A C_A^T the energy is
    ``sum_A n_A tr(h D_A) + 1/2 sum_AB (a_AB J_AB - b_AB K_AB)``, with
    ``J_AB = sum_pq (pp|qq)`` and ``K_AB = sum_pq (pq|qp)``.  ``kind`` is

    * ``'cahf'``: all states of the configuration;
    * ``'sahf'``: the highest spin of every shell, averaged over the relative
      orientation of the shell spins;
    * ``'high_spin'``: the highest total spin of the configuration;
    * a pair (A, B) of vector-coupling matrices, for which
      ``a = A n n`` and ``b = B n n / 2`` (one high-spin shell: 1 and 2).

    Returns ``(n, a, b)`` for the open shells.
    """
    shells = _shells(shells)
    m, e = np.array(shells, dtype=float).T
    n = e/m
    prod = np.outer(n, n)
    if not isinstance(kind, str):
        A, B = (np.asarray(x, dtype=float).reshape(len(m), len(m)) for x in kind)
        if not np.allclose(A, A.T) or not np.allclose(B, B.T):
            raise ValueError('vector-coupling matrices must be symmetric')
        return n, A*prod, .5*B*prod
    if kind not in ('cahf', 'sahf', 'high_spin'):
        raise ValueError(f'unknown average {kind!r}')
    a, b = prod.copy(), .5*prod
    up = np.minimum(e, m)
    down = e-up
    if kind == 'high_spin':
        b = (np.outer(up, up)+np.outer(down, down))/np.outer(m, m)
    for k, (mk, ek) in enumerate(zip(m, e)):
        if kind == 'cahf':
            pair = ek*(ek-1)/(2*mk*(2*mk-1))
            a[k, k], b[k, k] = 4*pair, 2*pair
        else:
            same = (up[k]*(up[k]-1)+down[k]*(down[k]-1))/(mk*(mk-1)) if mk > 1 else 0.
            a[k, k], b[k, k] = same+2*up[k]*down[k]/mk**2, same
    return n, a, b


def _with_closed(closed, n, a, b):
    """Add the closed shell, a filled shell without spin coupling to the others."""
    if not closed:
        return n, a, b
    n = np.append(2., n)
    full, half = np.outer(n, n), .5*np.outer(n, n)
    full[1:, 1:], half[1:, 1:] = a, b
    return n, full, half


def _rotation(xp, f, blocks, n, largest=.2):
    """Antisymmetric orbital rotation Q of Kollmar, gradient over the diagonal
    of the one-electron Hessian.  Nonpositive denominators become 0.2 Hartree
    (his choice).  He caps the elements but gives no value; 0.2 is ours."""
    q = xp.zeros(f[0].shape)
    for i, p in enumerate(blocks):
        for j, r in enumerate(blocks[i+1:], i+1):
            g = f[i]-f[j] if j < len(f) else f[i]
            weight = abs(n[i]-(n[j] if j < len(f) else 0.)) or 1.
            d = xp.diag(g)/weight
            d = d[r][None]-d[p][:, None]
            q[p, r] = xp.clip(g[p, r]/weight/xp.where(d > 0, d, .2), -largest, largest)
            q[r, p] = -q[p, r].T
    return q


def _rotate(xp, c, x):
    """C exp(X) to second order with Schmidt orthonormalization."""
    u, t = xp.linalg.qr(xp.eye(len(x))+x+.5*x @ x)
    return c @ (u*xp.sign(xp.diag(t)))


def _extrapolate(xp, history):
    """DIIS over rotation angles; ``history`` lists (Q, accumulated angle)."""
    n = len(history)
    q = xp.stack([x for x, _ in history])
    m = np.ones((n+1, n+1))
    m[n, n] = 0.
    m[:n, :n] = host(xp.einsum('ipq,jpq->ij', q, q))
    m[:n, :n] /= max(m[n-1, n-1], 1.e-300)
    t = np.linalg.lstsq(m, np.append(np.zeros(n), 1.), rcond=1.e-14)[0][:n]
    return sum(k*(x+y) for k, (x, y) in zip(t, history))


def average_scf(mf, shells, kind='cahf', *, mo_coeff=None, conv_tol=1.e-10,
                conv_tol_grad=1.e-6, max_cycle=200, min_gap=.3, update='diagonalize'):
    """Optimize the orbitals of an averaged open-shell configuration.

    ``shells`` lists (orbitals, electrons) of the open shells and ``kind`` is
    explained in ``coupling``.  ``mf`` supplies the integrals and J/K (a
    PySCF or GPU4PySCF Hartree-Fock object) and, unless ``mo_coeff`` is
    given, the starting orbitals, ordered closed, open shells, virtual.  The
    shells keep this order.  ``min_gap`` (Hartree) is the least separation of
    neighbouring shells in the update; it does not enter the result.
    ``update='rotate'`` replaces the diagonalization by the orbital rotations
    of Kollmar with DIIS over the last five cycles; ``min_gap`` is not used.

    Returns ``e_tot``, ``mo_coeff``, ``mo_energy`` (eigenvalues of F_A/n_A,
    virtual orbitals in the mean field of all electrons), ``mo_occ``,
    ``shells`` (slices: closed, open, ..., virtual), the coefficients
    ``occupation``, ``a``, ``b``, ``grad`` and ``cycles``.  Raises
    RuntimeError if not converged.
    """
    _mean_field(mf)
    if update not in ('diagonalize', 'rotate'):
        raise ValueError("update: 'diagonalize' or 'rotate'")
    if hasattr(mf, 'xc'):
        raise NotImplementedError('averaged open shells are defined for Hartree-Fock only')
    c = mf.mo_coeff if mo_coeff is None else mo_coeff
    if c is None or c.ndim != 2:
        raise ValueError('restricted starting orbitals are required')
    xp = array_module(c)
    c = real_array(xp, c, 'orbitals')
    n, a, b = coupling(shells, kind)
    sizes = [k for k, _ in _shells(shells)]
    rest = mf.mol.nelectron-sum(k for _, k in _shells(shells))
    nmo = c.shape[1]
    if rest < 0 or rest % 2 or rest//2+sum(sizes) > nmo:
        raise ValueError('the open shells do not fit the number of electrons')
    if rest:
        sizes = [rest//2, *sizes]
    n, a, b = _with_closed(rest//2, n, a, b)
    edge = np.append(0, np.cumsum(sizes))
    blocks = [slice(int(i), int(j)) for i, j in zip(edge[:-1], edge[1:])]
    if edge[-1] < nmo:
        blocks.append(slice(int(edge[-1]), nmo))
    ns = len(sizes)
    h, s = xp.asarray(mf.get_hcore()), xp.asarray(mf.get_ovlp())
    if not xp.allclose(c.T @ s @ c, xp.eye(nmo), rtol=0., atol=1.e-8):
        raise ValueError('nonorthonormal starting orbitals')
    c0, sc0 = c, s @ c
    wa, wb, wn = (xp.asarray(x) for x in (a, b, n))
    accelerate = lib_diis.DIIS()
    accelerate.space = 10
    energy, history, angle = None, [], xp.zeros((nmo, nmo))
    for cycle in range(1, max_cycle+1):
        dm = xp.stack([c[:, k] @ c[:, k].T for k in blocks[:ns]])
        vj, vk = (xp.asarray(x) for x in mf.get_jk(mf.mol, dm, hermi=1))
        f = wn[:, None, None]*h+xp.einsum('ab,bpq->apq', wa, vj)-xp.einsum('ab,bpq->apq', wb, vk)
        last, energy = energy, .5*float(
            xp.einsum('apq,aqp->', wn[:, None, None]*h+f, dm))+float(mf.energy_nuc())
        f = c.T @ f @ c
        mean = c.T @ (h+xp.einsum('b,bpq->pq', wn, vj-.5*vk)) @ c
        # One matrix whose off-diagonal blocks are the orbital gradient.
        eff, err = xp.zeros((nmo, nmo)), xp.zeros((nmo, nmo))
        for i, p in enumerate(blocks):
            eff[p, p] = f[i][p, p]/n[i] if i < ns else mean[p, p]
            for j, q in enumerate(blocks[i+1:], i+1):
                g = f[i][p, q]-(f[j][p, q] if j < ns else 0.)
                gap = n[i]-(n[j] if j < ns else 0.)
                eff[p, q] = g/gap if gap > .2 else g
                eff[q, p] = eff[p, q].T
                err[p, q], err[q, p] = g, -g.T
        grad = 2*float(abs(err).max())
        if not np.isfinite(energy) or not np.isfinite(grad):
            raise RuntimeError('nonfinite averaged SCF')
        if grad < conv_tol_grad and last is not None and abs(energy-last) < conv_tol:
            break
        if update == 'rotate':
            history = [*history[-4:], (_rotation(xp, f, blocks, n), angle)]
            new = _extrapolate(xp, history)
            c, angle = _rotate(xp, c, new-angle), new
            continue
        w = c.T @ sc0                                       # current from start basis
        mixed = accelerate.update(host(w.T @ eff @ w), host(w.T @ err @ w))
        work = w @ xp.asarray(mixed) @ w.T
        top = None
        for p in blocks:
            level = xp.linalg.eigvalsh(work[p, p])
            shift = 0. if top is None else max(0., top+min_gap-float(level[0]))
            work[p, p] += shift*xp.eye(p.stop-p.start)
            top = float(level[-1])+shift
        u = xp.linalg.eigh(work)[1]
        c = c0 @ xp.linalg.qr(w.T @ u)[0]
    else:
        raise RuntimeError(f'averaged SCF not converged, gradient {grad:.2e}')
    e, u = xp.zeros(nmo), xp.zeros((nmo, nmo))
    for p in blocks:
        e[p], u[p, p] = xp.linalg.eigh(eff[p, p])
    occ = np.zeros(nmo)
    for p, k in zip(blocks, n):
        occ[p] = k
    return dict(e_tot=energy, mo_coeff=c @ u, mo_energy=host(e), mo_occ=occ,
                shells=blocks, occupation=n, a=a, b=b, grad=grad, cycles=cycle)

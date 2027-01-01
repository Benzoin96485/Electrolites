"""RHF EOM-CCSD(2) commutator and analytic MP1 adjoint.

The reference is canonical along the whole perturbation path. Both F_ov and
T1 vanish identically. Keep full F_oo and F_vv for the derivative, including
the rotations that would be singular in eigenvalue-only denominators.
"""
from .dlpno import reverse as ad

_BLOCKS = ('ovov', 'ovoo', 'ovvv', 'oooo', 'oovv')


def _unpack(x, sector, o, v, xp, dual=False):
    """Lift a packed vector or covector to dense spatial coordinates."""
    if sector == 'IP':
        return x[:o], x[o:].reshape(o, o, v)
    if sector == 'EA':
        return x[:v], x[v:].reshape(o, v, v)
    n = o*v
    i, j = xp.tril_indices(n)
    d = xp.empty((n, n))
    # Packed left vectors already include the spin metric. Only undo
    # the duplication implicit in forming a full pair-symmetric array.
    a = x[n:] if not dual else x[n:] * xp.where(i == j, 1., .5)
    d[i, j] = d[j, i] = a
    return x[:n].reshape(o, v), d.reshape(o, v, o, v).transpose(0, 2, 1, 3)


def _sigma(sector, t, foo, fvv, g, h, p, oooo, oovv, r1, r2):
    """Spatial [Hbar,R], excluding only the bare (ae|bf) ladder.

    h = (ia|jk), p = (ia|bc), g = (ia|jb). All sectors share dressed
    hole/particle energies and the two mixed two-body intermediates.
    In particular, the doubles-from-singles terms do not contain R1
    times the unperturbed CC singles residual (nonzero at MP1).
    """
    e = ad.einsum
    gx = 2*g - g.transpose(0, 3, 2, 1)
    fo = foo + e('kcld,ilcd->ki', gx, t)
    fv = fvv - e('kcld,klad->ac', gx, t)
    w = (g.transpose(0, 3, 1, 2) + e('kcld,ilad->kaci', gx, t)
         - e('kcld,liad->kaci', g, t))
    u = oovv.transpose(0, 2, 1, 3) - e('kcld,ilcb->kbid', g, t)
    if sector != 'EA':
        holes = oooo.transpose(0, 2, 1, 3) + e('kcld,ijcd->klij', g, t)
        hh = h.transpose(2, 0, 3, 1)
        wh = (h.transpose(3, 1, 2, 0)
              + e('ldki,ljdb->kbij', h, 2*t - t.transpose(1, 0, 2, 3))
              - e('kdli,ljdb->kbij', h, t) + e('kcbd,jidc->kbij', p, t)
              - e('kclj,libc->kbij', h, t))
    if sector != 'IP':
        wp = (p.transpose(3, 1, 2, 0)
              + e('ldac,ljdb->abcj', p, 2*t - t.transpose(0, 1, 3, 2))
              - e('lcad,ljdb->abcj', p, t) - e('kcbd,jkda->abcj', p, t)
              + e('kclj,lkba->abcj', h, t))

    if sector == 'IP':
        a = (-e('ki,k->i', fo, r1) - 2*e('klid,kld->i', hh, r2)
             + e('lkid,kld->i', hh, r2))
        b = (-e('kbij,k->ijb', wh, r1) + e('bd,ijd->ijb', fv, r2)
             - e('ki,kjb->ijb', fo, r2) - e('lj,ilb->ijb', fo, r2)
             + e('klij,klb->ijb', holes, r2)
             + 2*e('lbdj,ild->ijb', w, r2) - e('kbdj,kid->ijb', w, r2)
             - e('lbjd,ild->ijb', u, r2) - e('kbid,kjd->ijb', u, r2)
             - e('c,ijcb->ijb', e('kcld,kld->c', gx, r2), t))
        return a, b
    if sector == 'EA':
        a = (e('ac,c->a', fv, r1) + 2*e('ldac,lcd->a', p, r2)
             - e('lcad,lcd->a', p, r2))
        b = (e('abcj,c->jab', wp, r1) + e('ac,jcb->jab', fv, r2)
             + e('bd,jad->jab', fv, r2) - e('lj,lab->jab', fo, r2)
             + 2*e('lbdj,lad->jab', w, r2) - e('lbcj,lca->jab', w, r2)
             - e('lbjd,lad->jab', u, r2) - e('lajc,lcb->jab', u, r2)
             + e('jkl,klab->jab', e('kcld,jcd->jkl', g, r2), t)
             - e('k,kjab->jab', e('kcld,lcd->k', gx, r2), t))
        return a, b

    theta = 2*r2 - r2.transpose(0, 1, 3, 2)
    cross = -u.transpose(0, 1, 3, 2)
    ring = w + .5*cross
    a = (e('ae,ie->ia', fv, r1) - e('mi,ma->ia', fo, r1)
         + 2*e('maei,me->ia', ring, r1) + e('mfae,mife->ia', p, theta)
         - e('mnie,mnae->ia', hh, theta))
    pp = 2*e('meaf,me->af', p, r1) - e('mfae,me->af', p, r1)
    ho = 2*e('nmie,me->ni', hh, r1) - e('mnie,me->ni', hh, r1)
    x = e('mbej,imea->jiab', cross, r2)
    b = (.5*e('mnij,mnab->ijab', holes, r2)
         + e('be,ijae->ijab', fv, r2) - e('mj,imab->ijab', fo, r2)
         + e('af,ijfb->ijab', pp, t) - e('ni,njab->ijab', ho, t)
         - e('mbij,ma->ijab', wh, r1) + e('abej,ie->ijab', wp, r1)
         + x + .5*x.transpose(0, 1, 3, 2) + e('mbej,imae->ijab', ring, theta)
         - e('eb,ijea->jiab', e('menf,mnbf->eb', g, theta), t)
         - e('mj,miab->ijba', e('nemf,imef->ni', g, theta), t)
         + .5*e('mnij,mnab->ijab', e('menf,ijef->mnij', g, r2), t))
    return a, b + b.transpose(1, 0, 3, 2)


def _ladder(l2, r2, scale, add, xp):
    """Stream d(L.J.R)/d(ae|bf) without retaining a v^4 tensor."""
    v = r2.shape[-1]
    a, b = (x.reshape(-1, v, v) for x in (l2, r2))
    step = max(1, (64 << 20)//(8*v**3))
    for i in range(0, v, step):
        block = xp.einsum('kab,kef->aebf', a[:, i:i+step], b, optimize=True)
        add('vvvv', block * scale, i)


def densities(sector, t, eri, pairs, add, xp):
    """Emit d(E_MP2 + L.J.R)/d(ERI) and return Fock derivatives.

    Multiple biorthogonal pairs define the trace divided by the root
    count. The empty sequence selects just E_MP2. Derivatives of T2 are
    eliminated using the transpose of its *MP1* equation.
    """
    o, _, v, _ = t.shape
    f = eri.fock
    fo, fv = ad.Variable(f[:o, :o]), ad.Variable(f[o:, o:])
    x = ad.Variable(t)
    g = {key: ad.Variable(getattr(eri, key)) for key in _BLOCKS}
    ov = g['ovov']
    energy = ad.einsum('iajb,ijab->', 2*ov - ov.transpose(0, 3, 2, 1), x)
    for left, right in pairs:
        l1, l2 = _unpack(xp.asarray(left), sector, o, v, xp, dual=True)
        r1, r2 = _unpack(xp.asarray(right), sector, o, v, xp)
        a, b = _sigma(sector, x, fo, fv, *g.values(), r1, r2)
        energy = energy + ((a*l1).sum() + (b*l2).sum())/len(pairs)
        if sector != 'IP':
            _ladder(l2, r2, 1./len(pairs), add, xp)
    rhs, oo, vv, *bars = ad.gradients(energy, [x, fo, fv, *g.values()])
    # T_ij^ab = T_ji^ba. Project the adjoint before contracting a
    # representative occupied or virtual index with multiplicity two.
    eps = f.diagonal()
    gap = eps[:o, None] - eps[o:]
    lam = .5*(rhs+rhs.transpose(1, 0, 3, 2))
    lam /= gap[:, None, :, None] + gap[None, :, None, :]
    oo -= 2*xp.einsum('ijab,kjab->ik', lam, t, optimize=True)
    vv += 2*xp.einsum('ijab,ijcb->ac', lam, t, optimize=True)
    bars[0] += lam.transpose(0, 2, 1, 3)
    for key, value in zip(_BLOCKS, bars):
        if pairs or key == 'ovov':
            add(key, value, 0)
    return .5*(oo+oo.T), .5*(vv+vv.T)

"""Explicit second nuclear derivatives at a fixed raw RKB density."""
import numpy as np

from ._population import host
from ._sf_dhf import adjoint
from .isc.somf_gpu import cart_mol, deriv_basis, projection_residual


def _basis(mol):
    derived, t = deriv_basis(mol)
    if not projection_residual(mol, derived, t) < 1.e-10:
        raise ValueError('inaccurate derivative basis in the RKB Hessian')
    return derived, t


def _completion(h):
    idx = np.arange(len(h))
    h[idx, idx] = 0.
    h[idx, idx] = -h.sum(axis=1)
    return h


def _weights(sys, d, i, j, pauli=False):
    """Energy coefficient for each spatial integral [bra, ket]."""
    n, m = sys.n, sys.m
    block = d[m*j:m*(j+1), m*i:m*(i+1)].reshape(2, n, 2, n)
    xp = sys.xp
    if pauli:
        return xp.einsum('ast,tjsi->aij', sys.q[[1, 2, 3, 0]], block).real
    return xp.einsum('sjsi->ij', block).real


def _group(center, pair):
    return (center @ pair @ center.T).transpose(2, 3, 0, 1)


def _attraction(sys, labels, wl, ws):
    """Move each attractive potential with its own point or Gaussian nucleus."""
    mol, xp, n = sys.mol, sys.xp, sys.n
    total = xp.zeros((mol.natm, mol.natm, 3, 3))

    def energy(a, b):
        ll = xp.asarray(mol.intor('int1e_'+a, comp=9)).reshape(3, 3, n, n)
        ss = xp.asarray(mol.intor('int1e_'+b, comp=36)).reshape(3, 3, 4, n, n)
        return ll*wl+xp.einsum('xykij,kij->xyij', ss, ws)

    for atom in range(mol.natm):
        z = mol.atom_charge(atom)
        if not z:
            continue
        with mol.with_rinv_zeta(0.), mol.with_rinv_at_nucleus(atom):
            same = energy('ipiprinv', 'ipipsprinvsp')
            mixed = energy('iprinvip', 'ipsprinvspip')
        # Differentiate each AO coordinate relative to this nucleus.
        eta = labels.copy()
        eta[atom] -= 1.
        total -= 2*z*(_group(eta, mixed)+_group(eta, xp.eye(n)*same.sum(-1)[..., None]))
    return total


def _field(sys, response, labels, wl, ws, state):
    mol, xp = sys.mol, sys.xp
    aux, t = _basis(mol)
    with aux.with_common_orig(sys.origin):
        ll = aux.intor('int1e_r')
        ss = aux.intor('int1e_sprsp').reshape(3, 4, aux.nao, aux.nao)
    t = xp.asarray(t)
    large = xp.asarray(np.einsum('a,aij->ij', sys.field, ll))
    small = xp.asarray(np.einsum('a,akij->kij', sys.field, ss))
    val = xp.einsum('xip,pq,yjq->xyij', t, large, t, optimize=True)*wl
    val += xp.einsum('xip,apq,yjq,aij->xyij', t, small, t, ws, optimize=True)
    out = _completion(2.*_group(labels, val))
    # Under a common displacement u, h_field acquires (F.u) S.
    shift = xp.einsum('nxij,ji->nx', response.metric, state.rkb_density).real
    ids = list(response.atoms)
    out[ids, ids] += shift[:, :, None]*xp.asarray(sys.field)
    return out


def one_body(state, response):
    """Explicit h_AB and S_AB terms, including the metric of the small basis."""
    sys = state._system
    m, xp, n, c = sys.mol, sys.xp, sys.n, sys.c
    labels = xp.zeros((m.natm, n))
    for i, (a, b) in enumerate(m.aoslice_by_atom()[:, 2:]):
        labels[i, a:b] = 1.
    d = state.rkb_density
    r = xp.vstack((state.large, state.small))
    y = r @ (state.density @ state.fock @ state.density) @ adjoint(r)
    wl, ws = _weights(sys, d, 0, 0), _weights(sys, d, 1, 1, True)
    wk = c*(_weights(sys, d, 0, 1)+_weights(sys, d, 1, 0))-2.*c*c*ws[3]
    ov = xp.asarray(m.intor('int1e_ipovlpip')).reshape(3, 3, n, n)
    kin = 2.*xp.asarray(m.intor('int1e_ipkinip')).reshape(3, 3, n, n)
    one = _completion(2.*_group(labels, kin*wk))
    one += _attraction(sys, labels, wl, ws)
    if np.any(sys.field):
        one += _field(sys, response, labels, wl, ws, state)
    metric = ov*_weights(sys, y, 0, 0)+kin*_weights(sys, y, 1, 1)
    metric = _completion(-2.*_group(labels, metric))
    ids = list(response.atoms)
    core = host(one)[ids][:, ids]
    if np.any(sys.qfield):
        from ._spinor_qfield import second
        core += second(state, response.atoms, labels)
    return core, host(metric)[ids][:, ids]


def _quartets(loc, limits, capacity, budget):
    """Bisect shell ranges until the full real Pauli derivative fits."""
    sizes = [loc[hi]-loc[lo] for lo, hi in limits]
    if not min(sizes):
        return
    volume = int(np.prod(sizes))
    if volume <= min(capacity, budget):
        yield tuple(x for r in limits for x in r), tuple(slice(loc[i], loc[j]) for i, j in limits)
        return
    axes = [i for i, (lo, hi) in enumerate(limits) if hi-lo > 1]
    if not axes:
        if volume > budget:
            raise MemoryError('a single derivative shell quartet exceeds the Hessian budget')
        yield tuple(x for r in limits for x in r), tuple(slice(loc[i], loc[j]) for i, j in limits)
        return
    axis = max(axes, key=lambda i: sizes[i])
    lo, hi = limits[axis]
    mid = (lo+hi)//2
    for part in ((lo, mid), (mid, hi)):
        sub = limits[:axis]+[part]+limits[axis+1:]
        yield from _quartets(loc, sub, capacity, budget)


def _pair(xp, qa, qb, cross, charge1, charge2, slices):
    i, j, k, l_ = slices
    p = xp.einsum('axy,jkyz,bzw->bajkxw', qa, cross[j, k], qb, optimize=True)
    pair = xp.einsum('bajkxy,ilxy->baijkl', p, cross[i, l_].conj())
    pair.real[...] -= xp.einsum('aij,bkl->baijkl', charge1[:, i, j], charge2[:, k, l_]).real
    return pair.real


def two_body(state, atoms, memory, reserve):
    """Frozen-density Coulomb Hessian with both nuclear derivatives explicit.

    For two different centers, differentiate the first bra with libcint.
    Insert the derivative basis in turn on each other leg. The projector
    contracted into the density commutes with the momentum operator of
    each small component. Same-center blocks follow by translation.
    """
    from ._spinor_raman import _density
    sys = state._system
    m, xp = sys.mol, sys.xp
    result = xp.zeros((m.natm, m.natm, 3, 3))
    original = cart_mol(m)
    aux, t = _basis(m)
    pair = original+aux
    n, offset = pair.nao, original.nbas
    loc = list(map(int, pair.ao_loc_nr()))
    standard = original.aoslice_by_atom()[:, :2]
    derivative = aux.aoslice_by_atom()[:, :2]+offset
    centers = [(i, j) for i in range(m.natm) for j in range(i+1, m.natm)
               if i in atoms or j in atoms]
    if not centers:
        return np.zeros((len(atoms), len(atoms), 3, 3))
    # The second center moves just one spatial factor in each quartet.
    # Project ordinary and differentiated spinor blocks once per direction.
    available = 1.e6*memory-reserve-16*160*n*n
    if available < 0:
        raise MemoryError('insufficient memory for the derivative basis density')
    cart = np.eye(m.nao) if m.cart else m.cart2sph_coeff()
    trans = xp.asarray(np.stack([np.vstack((cart, axis.T)) for axis in t]))
    transform = xp.kron(xp.eye(4), trans)
    dm = transform @ state.rkb_density @ transform.swapaxes(1, 2)
    del transform
    q = (sys.q[:1], sys.q[[1, 2, 3, 0]])
    charge = [xp.einsum('axy,nljyx->najl', q[u], _density(dm, u, u, n)) for u in (0, 1)]
    for u, v, label in ((0, 0, 'int2e_ip1'), (0, 1, 'int2e_ip1spsp2'),
                        (1, 0, 'int2e_ipspsp1'), (1, 1, 'int2e_ipspsp1spsp2')):
        qa, qb = q[u], q[v]
        a, b = len(qa), len(qb)
        cross = _density(dm, u, v, n)
        per = 8*(22*a*b+16)
        capacity, budget = int(160.e6/per), int(available/per)
        for i, j in centers:
            for leg in (1, 2, 3):
                limits = [tuple(standard[i])]+[(0, offset)]*3
                limits[leg] = tuple(derivative[j])
                for shells, slices in _quartets(loc, limits, capacity, budget):
                    shape = tuple(s.stop-s.start for s in slices)
                    raw = pair.intor(label, comp=3*a*b, shls_slice=shells)
                    g = xp.asarray(raw).reshape(3, b, a, *shape)
                    del raw
                    for axis in range(3):
                        p = _pair(xp, qa, qb, cross[axis], charge[u][axis], charge[v][axis], slices)
                        result[i, j, :, axis] -= 2.*xp.einsum('xbaijkl,baijkl->x', g, p)
                        del p
                    del g
    for i, j in centers:
        result[j, i] = result[i, j].T
    ids = list(atoms)
    return host(_completion(result))[ids][:, ids]

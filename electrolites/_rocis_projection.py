"""Canonical DFT/ROCIS projection using only the reduced CI and one-index densities."""
from collections import defaultdict

from ._population import array_module
from ._rocis_dft import hybrid_weight, lower_factors
from ._rocis_space import parity


def _difference(parent, reduced, rotation):
    """R.T diag(parent) R - diag(reduced) from two sets of diagonal entries."""
    xp = array_module(rotation)
    return (rotation.T @ (parent[..., None]*rotation)
            - reduced[..., None]*xp.eye(rotation.shape[1]))


def diagonals(mf, c, f, hf, occupied, virtual, rotation, batch):
    """Project the basis-dependent terms without forming a parent CI matrix."""
    xp = array_module(c)
    v = xp.asarray(virtual)
    cv = c[:, v]
    cr = cv @ rotation

    def fock(a):
        sub = a[:, v[:, None], v]
        return _difference(xp.diagonal(sub, axis1=1, axis2=2),
                           xp.diagonal(rotation.T @ sub @ rotation, axis1=1, axis2=2),
                           rotation)

    def contract(a, mo):
        return ((a @ mo)*mo).sum(axis=1)

    size = len(occupied), cr.shape[1], cr.shape[1]
    j, k = xp.empty(size), xp.empty(size)
    for start in range(0, len(occupied), batch):
        sl = slice(start, start+batch)
        u = c[:, occupied[sl]].T
        dm = u[:, :, None]*u[:, None, :]
        vj, vk = mf.get_jk(mf.mol, dm, hermi=1)
        for result, op in ((j, vj), (k, vk)):
            result[sl] = _difference(contract(op, cv), contract(op, cr), rotation)
    return fock(f), fock(hf), j, k


def _spin_matrices(i, a, opened, nmo, ref, position, columns, transform):
    """Metric and open-shell exchange factors in the orthonormal isa basis."""
    xp = array_module(transform)
    # Lower one of the spectator spins on the high-spin ia determinant.
    # Its signed row in the isa transform gives one row of the inverse
    # nonorthogonal-to-orthogonal change of basis, up to sqrt(3/2).
    up = ref ^ (1 << (nmo+i)) ^ (1 << a)
    rows, signs = [], []
    for t in opened:
        down = up ^ (1 << t) ^ (1 << (t+nmo))
        rows.append(position[down])
        signs.append(parity(up, t)*parity(down, t+nmo))
    z = transform[xp.asarray(rows)[:, None], columns]*xp.asarray(signs)[:, None]
    metric = 1.5*z.T @ z
    total = z.sum(axis=0)
    exchange = (z[:, :, None]*z[:, None, :]
                + .5*(z[:, :, None]*total[None, :] + total[:, None]*z[:, None, :]))
    return metric, exchange


def correct(h, spec, labels, dets, transform):
    """Add the noncommuting diagonal terms to the rebuilt Hamiltonian."""
    xp = array_module(h)
    ks, hf, j, k = spec['pno_terms']
    c1, c2, c3 = spec['dftcis']
    delta = ks-c3*hf
    closed = delta.mean(axis=0)
    direct, exchange = (c3-c1)*j, (c2-c3)*k
    indices = {int(p): r for r, p in enumerate(spec['active'])}
    groups = defaultdict(list)
    for r, label in enumerate(labels):
        if label[0] in ('sa', 'ia', 'isa', 'ista'):
            groups[label[:-1]].append(r)
    opened = [i for i, occ in enumerate(spec['occupation']) if occ == 1]
    position = {mask: r for r, mask in enumerate(dets)}
    for key, rows in groups.items():
        idx = xp.asarray(rows)
        i = indices[key[1]]
        if spec['change'] == 1:
            block = delta[0]+direct[i]
        elif spec['change'] == -1 and key[0] == 'sa':
            # HF weights s/(s-1) on the open-shell exchange of the virtual
            # and -1/(s-1) on its exchange with the donor.
            s = len(opened)
            weight = hybrid_weight(s, spec['hybrid'], c2)-c3*s/(s-1)
            block = delta[0]+direct[i]-exchange[i]/(s-1)+weight*(hf[1]-hf[0])
        elif spec['change'] == -1:
            # Only ia contains a virtual. The projected triplet coupled
            # to S-1 has HF open-shell exchange weight (s+2)/(2s).
            s = len(opened)
            b, _, w, g = lower_factors(s, spec['lower_exchange'])
            weight = b*spec['hybrid']+c2*g-c3*(s+2)/(2*s)
            block = closed+direct[i]+.5*w*(ks[0]-ks[1])+weight*(hf[1]-hf[0])
        elif key[0] == 'sa':
            block = delta[0]+direct[i]+exchange[i]
        elif key[0] == 'ia':
            block = closed+direct[i]+2*exchange[i]
        elif key[0] == 'ista':
            t, u = indices[key[2]], indices[key[3]]
            block = delta[0]+direct[u]+exchange[u]+direct[i]-direct[t]
        else:
            # Every virtual has the same order and phases of the spin
            # couplings for this hole. Only the external index rotates.
            s = len(opened)
            a = indices[labels[rows[0]][-1]]
            metric, spin = _spin_matrices(i, a, opened, len(indices), dets[0], position,
                                         idx[:s], transform)
            block = xp.kron(closed+direct[i], xp.eye(s))
            block += xp.kron((ks[0]-ks[1]+c3*(hf[1]-hf[0]))/3, metric)
            for t, factor in zip(opened, spin):
                block += xp.kron(exchange[t], factor)
        h[idx[:, None], idx] += block

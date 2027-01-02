"""Explicit London derivative of the molecular RI-J or RI-JK SCF potential."""
import numpy as np
from pyscf import df, lib
from scipy.linalg import cho_factor, cho_solve

_WORDS = 3e7


def _solve(metric, rhs):
    """Apply the real Coulomb metric inverse to columns of pair densities."""
    try:
        factor = cho_factor(metric, lower=True, overwrite_a=False)
    except np.linalg.LinAlgError:
        w, c = np.linalg.eigh(metric)
        keep = w > df.incore.LINEAR_DEP_THR
        b = c[:, keep]/np.sqrt(w[keep])
        return b @ (b.T @ rhs)
    return cho_solve(factor, rhs, overwrite_b=True)


def _jk(mol, aux, dm, xp, with_j, with_k):
    """One J and K per symmetric spin density, divided by i.

    Only the orbital pair carries a phase. For J the phase on the
    contracted density vanishes. The other K term is minus the transpose.
    Keep packed real pairs on the host and stream phase blocks.
    """
    from ._population import host

    n = mol.nao
    loc = aux.ao_loc_nr()
    size = max(1, int(_WORDS/(6*n*n)))
    if with_j:
        # Pack the symmetric density including the off-diagonal multiplicity.
        rows, cols = np.tril_indices(n)
        packed = host(dm)[:, rows, cols].T.copy()
        packed[rows != cols] *= 2
    metric = aux.intor('int2c2e', hermi=1)

    def blocks():
        start = 0
        while start < aux.nbas:
            stop = max(start+1, int(np.searchsorted(loc, loc[start]+size, side='right'))-1)
            shells = (0, mol.nbas, 0, mol.nbas, start, stop)
            yield slice(loc[start], loc[stop]), shells
            start = stop

    if with_k:
        raw = df.incore.aux_e2(mol, aux, aosym='s2ij').T
        x = _solve(metric, raw)
        del raw
        q = x @ packed if with_j else None
    else:
        charges = np.empty((aux.nao, len(dm)))
        for sl, shells in blocks():
            raw = df.incore.aux_e2(mol, aux, aosym='s2ij', shls_slice=shells)
            charges[sl] = raw.T @ packed
        q = _solve(metric, charges)
    del metric
    shape = (len(dm), 3, n, n)
    j = xp.zeros(shape) if with_j else None
    k = xp.zeros(shape) if with_k else None
    for sl, shells in blocks():
        phase = -xp.asarray(df.incore.aux_e2(mol, aux, 'int3c2e_ig1', 's1', 3,
                                            shls_slice=shells))
        if with_j:
            j += (phase @ xp.asarray(q[sl])).transpose(3, 0, 1, 2)
        if with_k:
            b = xp.asarray(lib.unpack_tril(np.ascontiguousarray(x[sl])))
            left = phase.reshape(3*n, -1)
            for out, d in zip(k, dm):
                right = xp.ascontiguousarray((d @ b).transpose(1, 0, 2)).reshape(-1, n)
                out += (left @ right).reshape(3, n, n)
    if with_k:
        k -= k.swapaxes(-1, -2).copy()
    return j, k


def potential(mf, dm, rsh, xp, *, host_2e=None):
    """Full explicit London potential of a fitted reference, including LR exchange."""
    from . import nmr

    fit = mf.with_df
    mol = mf.mol
    if mol.omega or not hasattr(fit, 'auxbasis'):
        raise NotImplementedError('requires molecular Coulomb density fitting')
    aux = getattr(fit, 'auxmol', None)
    if aux is None:
        aux = df.addons.make_auxmol(mol, fit.auxbasis)
    direct_k = getattr(mf, 'only_dfj', False)
    omega, alpha, hyb = rsh
    fac = .5 if len(dm) == 1 else 1.
    dm = xp.asarray(dm)
    j, k = _jk(mol, aux, dm, xp, True, hyb != 0 and not direct_k)
    out = xp.broadcast_to(j.sum(axis=0), j.shape).copy()
    if hyb:
        if direct_k:
            k = nmr.long_range_k(mol, dm, 0., xp, host_2e=host_2e)
        out -= fac*hyb*k
    if omega and alpha != hyb:
        if direct_k:
            k = nmr.long_range_k(mol, dm, omega, xp, host_2e=host_2e)
        else:
            with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
                k = _jk(mol, aux, dm, xp, False, True)[1]
        out -= fac*(alpha-hyb)*k
    return out

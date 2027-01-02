"""Explicit second London derivative of fitted SCF interactions."""
import numpy as np
from pyscf import df, gto

from ._london_df import _solve
from ._population import array_module, host

_WORDS = 15_000_000


def _phase_second(mol, aux, start=0, stop=None):
    """The nine (gg μν|P) integrals with a unit function on the last index.

    libcint provides gg1 on a pair of orbital products. Setting the last
    s Gaussian equal to one leaves a single charge function on electron 2.
    The shell slice retains three indices and never builds an AO quartet.
    """
    unit = gto.fakemol_for_charges(np.zeros((1, 3)), expnt=1.)
    unit.cart = mol.cart
    unit._env[unit._bas[0, gto.PTR_EXP]] = 0.
    unit._env[unit._bas[0, gto.PTR_COEFF]] = np.sqrt(4*np.pi)
    n, k = mol.nbas, mol.nbas+aux.nbas
    shells = (0, n, 0, n, n+start, k if stop is None else n+stop, k, k+1)
    return (mol+aux+unit).intor('int2e_gg1', comp=9, aosym='s1', shls_slice=shells)[..., 0]


def _interaction(mol, aux, co, fac, xp, with_j, exchange):
    """Contract the two phase derivatives after projecting into occupied space.

    Only the orbital pair carries a phase. For symmetric dm, B' dm
    vanishes. In K the mixed term is positive inside the exchange
    integral because B'/i is antisymmetric in the occupied indices.
    """
    n, naux = mol.nao, aux.nao
    loc = aux.ao_loc_nr()
    size = max(1, int(_WORDS/(9*n*n)))

    def blocks():
        start = 0
        while start < aux.nbas:
            stop = max(start+1, int(np.searchsorted(loc, loc[start]+size, side='right'))-1)
            yield slice(loc[start], loc[stop]), start, stop
            start = stop

    # Store the charge and the three first derivatives per occupied pair
    # for K. A J-only build needs just the total scalar charge per auxiliary.
    dm = fac*sum(c @ c.T for c in co) if with_j else None
    width = int(with_j)
    pairs = []
    if exchange:
        for c in co:
            k = c.shape[1]
            if k:
                pairs.append((xp.asarray(c), slice(width, width+4*k*k)))
                width += 4*k*k
    rhs = np.empty((naux, width))
    for sl, start, stop in blocks():
        shells = (0, mol.nbas, 0, mol.nbas, start, stop)
        b = df.incore.aux_e2(mol, aux, aosym='s1', shls_slice=shells)
        if with_j:
            rhs[sl, 0] = np.einsum('ijp,ji->p', b, dm)
        if pairs:
            v = xp.asarray(b.transpose(2, 0, 1))
            phase = df.incore.aux_e2(mol, aux, 'int3c2e_ig1', 's1', 3, shls_slice=shells)
            dv = xp.asarray(phase.transpose(3, 0, 1, 2))
            for c, cols in pairs:
                t = rhs[sl, cols].reshape(len(v), 4, -1)
                t[:, 0] = host(c.T @ v @ c).reshape(len(v), -1)
                t[:, 1:] = host(c.T @ dv @ c).reshape(len(v), 3, -1)
            del v, dv, phase
        del b

    # The auxiliary basis is real and field independent. One metric
    # factorization handles all columns, with the fit's rank cutoff.
    x = _solve(aux.intor('int2c2e', hermi=1), rhs.copy(order='F'))
    result = xp.zeros((3, 3))
    for sl, start, stop in blocks():
        count = sl.stop-sl.start
        weight = xp.zeros((count, n, n))
        if with_j:
            weight += xp.asarray(x[sl, 0])[:, None, None]*xp.asarray(dm)
        for c, cols in pairs:
            k = c.shape[1]
            a = xp.asarray(rhs[sl, cols].reshape(count, 4, k*k)[:, 1:])
            y = xp.asarray(x[sl, cols].reshape(count, 4, k*k))
            weight -= exchange*fac*(c @ y[:, 0].reshape(count, k, k) @ c.T)
            result -= exchange*fac*xp.einsum('pai,pbi->ab', a, y[:, 1:])
        phase2 = xp.asarray(_phase_second(mol, aux, start, stop))
        result += xp.einsum('xijp,pij->x', phase2, weight).reshape(3, 3)
        del phase2, weight
    return host(result)


def curvature(mf, co, fac, rsh):
    """All fitted contributions to the explicit curvature, including LR K."""
    mol = mf.mol
    xp = array_module(mf.mo_coeff)
    aux = getattr(mf.with_df, 'auxmol', None)
    if aux is None:
        aux = df.addons.make_auxmol(mol, mf.with_df.auxbasis)
    omega, alpha, hyb = rsh
    direct = getattr(mf, 'only_dfj', False)
    out = _interaction(mol, aux, co, fac, xp, True, 0. if direct else hyb)
    if not direct and omega and alpha != hyb:
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
            out += _interaction(mol, aux, co, fac, xp, False, alpha-hyb)
    return out

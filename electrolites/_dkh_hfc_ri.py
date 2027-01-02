"""Moving RI-J and RI-K operators for the DKH orbital response."""
import numpy as np
from pyscf import df, lib


def _centers(mol, xp):
    p, q = mol.aoslice_by_atom()[:, 2:].T
    return xp.asarray(np.repeat(np.arange(mol.natm), q-p))


def _rank(fit, omega):
    """Read the rank actually used for K, including an erf fit."""
    if omega:
        fit = getattr(fit, '_rsh_df', {}).get('%.6f' % omega)
    b = getattr(fit, '_cderi', None)
    if isinstance(b, dict):
        b = tuple(b.values())
    if isinstance(b, (tuple, list)):
        return sum(x.shape[0] for x in b)
    if b is not None:
        return fit.get_naoaux()


def _factors(metric, b, rank, xp):
    """X and a derivative T such that d(Bᵀ M⁺ B) = Tᵀ X + Xᵀ T.

    PySCF attempts Cholesky first and may truncate the Coulomb metric
    after a failed factorization. Follow the reference rank. With a
    truncated metric the retained eigenspace also moves.
    """
    w, u = xp.linalg.eigh(metric)
    if rank is None:
        rank = len(w)
    if not 0 < rank <= len(w):
        raise ValueError('invalid RI auxiliary rank')
    if rank == len(w):
        if float(w[0]) <= 1.e-12 * float(w[-1]):
            raise ValueError('ill-conditioned full-rank RI metric for DKH hyperfine response')
        x = u @ ((u.T @ b)/w[:, None])

        def tangent(db, left):
            # Each side supplies one index derivative of M.
            return db - left @ x
    else:
        # A smooth eigenvalue cutoff must separate the two subspaces.
        tol = df.incore.LINEAR_DEP_THR
        low, high = w[:-rank], w[-rank:]
        if not float(low[-1]) < tol < float(high[0]):
            raise ValueError('inconsistent RI cutoff and fitted rank for DKH response')
        discard, keep = u[:, :-rank], u[:, -rank:]
        x = (keep.T @ b)/high[:, None]
        residual = discard.T @ b
        inv_gap = 1./(high[:, None]-low)

        def tangent(db, left):
            # The divided difference of the truncated inverse between
            # retained and discarded vectors is 1/(high*(high-low)).
            block = keep.T @ (left+left.T)
            rotation = ((block @ discard)*inv_gap) @ residual
            return keep.T @ db - .5*(block @ keep) @ x + rotation
    return x, tangent


def _terms(mol, aux, rank, axes, xp):
    """Directional changes of the AO factors, without four-index storage."""
    m = xp.asarray(aux.intor('int2c2e', hermi=1))
    b = xp.asarray(df.incore.aux_e2(mol, aux)).reshape(-1, aux.nao).T
    x, tangent = _factors(m, b, rank, xp)
    del b, m
    db = -xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3))
    dm = -xp.asarray(aux.intor('int2c2e_ip1', comp=3))
    ao, centers = _centers(mol, xp), _centers(aux, xp)
    for v in axes:
        # Translate both Gaussian orbitals relative to the auxiliary center.
        a = xp.einsum('xijP,iPx->ijP', db, v[ao, None]-v[centers])
        delta = (a+a.swapaxes(0, 1)).reshape(-1, aux.nao).T
        left = xp.einsum('xPQ,Px->PQ', dm, v[centers])
        yield x, tangent(delta, left)


def derivatives(mf, operators, dm, odd, axes, xp):
    """Apply dJ and dK to the ground and dK to the skew SOC densities."""
    mol, fit = mf.mol, mf.with_df
    aux = getattr(fit, 'auxmol', None)
    if aux is None:
        aux = df.make_auxmol(mol, fit.auxbasis)
    if aux.natm != mol.natm or not np.allclose(aux.atom_coords(), mol.atom_coords()):
        raise ValueError('the DKH auxiliary basis must move with the molecule')
    n, p = mol.nao, aux.nao
    words = 12*(p*n*n+p*p)+8*len(axes)*n*n
    budget = (mf.max_memory-lib.current_memory()[0])*1.e6
    if xp is not np:
        from gpu4pyscf.lib.cupy_helper import get_avail_mem
        budget = min(budget, get_avail_mem())
    if 8*words > budget:
        raise MemoryError('insufficient memory for DKH hyperfine RI derivatives')
    even = xp.zeros((2, len(axes), n, n))
    spin = xp.zeros((2, len(axes), 3, n, n))
    total = dm.sum(axis=0).ravel()
    for omega, j, k in operators:
        rank = _rank(fit, omega)
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
            for r, (x, t) in enumerate(_terms(mol, aux, rank, axes, xp)):
                if j:
                    even[:, r] += j*(t.T @ (x @ total)+x.T @ (t @ total)).reshape(n, n)
                if k:
                    # T and X are symmetric in each AO pair. The second
                    # exchange term is plus/minus the transpose of the first.
                    tx = t.reshape(-1, n, n)
                    right = x.reshape(-1, n)
                    for s in range(2):
                        for a, d in enumerate([dm[s], *odd[s]]):
                            left = (d.T @ tx).reshape(-1, n)
                            half = left.T @ right
                            if a:
                                spin[s, r, a-1] -= k*(half-half.T)
                            else:
                                even[s, r] -= k*(half+half.T)
    return even, spin

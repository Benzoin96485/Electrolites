"""Analytic static response of a higher-order FIC-NEVPT energy.

The energy solver works with contracted strings. Its moving basis is
differentiated here with sparse, spin-free excitation maps on determinants.
This is intended for small correlated spaces. No property finite differences
or full-space Hamiltonian diagonalizations are needed.
"""
from dataclasses import dataclass
from math import comb

import numpy as np
from pyscf.fci import direct_spin1, spin_op
from scipy import linalg, sparse

from electrolites._population import host, real_array
from electrolites.fic_nevpt_properties import Properties, _amplitudes
from electrolites.mrpt2_ref import FullSpace, embed_ci
from electrolites.mrpt2_sym import class_pattern

__all__ = ['RelaxedProperties']


def _sym(x):
    return (x + x.swapaxes(-2, -1)) * .5


def _check_close(x, y, what, tol=1e-8):
    if not np.allclose(host(x), host(y), atol=tol, rtol=tol):
        raise ArithmeticError(f'inconsistent {what} in FIC response')


def _jk(xp, g, d):
    """Spin-averaged J - K/2, also the adjoint on symmetric matrices."""
    return xp.einsum('pqrs,...rs->...pq', g, d) - .5 * xp.einsum('prsq,...rs->...pq', g, d)


def _resolvent(data, gap_tol):
    """(H_act - E_act)^-1 orthogonal to the selected root at fixed S, M_S."""
    string = data.string
    n, ne = string.sp.norb, string.sp.nelec
    ci = string._half[()]
    c, k = ci.ravel(), ci.size
    _check_close(c @ c, 1., 'CASCI normalization')
    addr, h = direct_spin1.pspace(string.h, string.g, n, ne, np=k)
    perm = np.argsort(addr)
    h = h[np.ix_(perm, perm)]
    _check_close(h @ c - data.eH * c, 0., 'CASCI eigenvector')
    s2 = np.array([spin_op.contract_ss(v, n, ne).ravel()
                   for v in np.eye(k).reshape((k,) + ci.shape)])
    spin = c @ s2 @ c
    _check_close(s2 @ c, spin * c, 'CASCI spin')
    w, u = np.linalg.eigh(s2)
    v = u[:, abs(w - spin) < 1e-7]
    v = v @ linalg.null_space((c @ v)[None, :])
    w, u = np.linalg.eigh(v.T @ h @ v)
    w -= data.eH
    gap = np.min(abs(w), initial=np.inf)
    if gap <= gap_tol:
        raise ValueError(f'near-degenerate same-spin CASCI root (gap {gap:.3g} Eh)')
    a = v @ u
    return (a / w) @ a.T, gap


def _check_size(r, max_memory, pairs, nstates, *, davidson=False):
    """Conservative working array estimate before building string links."""
    data = r._space.data
    n, m, nc = len(r._dm0), nstates, data.dims['c']
    ci = data.string._half[()]
    na, nb = data.string.sp.nelec
    ndet = comb(n, nc + na) * comb(n, nc + nb)
    nraw = r.dimension + r._space.removed
    # E_pq |psi_i>, sparse excitation maps, raw block Gram matrices,
    # active-space Hamiltonian, spin basis and (m+1) order densities.
    words = ((6*m + 20) * n**2 * ndet + 12 * ci.size**2
             + (24 * ci.size + 6*m) * nraw + 14 * (m+1) * n**4)
    if pairs:
        words += (12 * (m+1) + 8) * (n+r.nfrozen)**4
        if r._density_fit is not None:
            aux = r._density_fit.auxmol
            if aux is None:
                raise ValueError('the auxiliary basis changed after the energy solve')
            p, nao = aux.nao, r.mo_coeff.shape[0]
            words += (14 + 6*(m+1))*p*nao**2 + (10 + 5*(m+1))*p*p
    if davidson:
        # Orthonormal FIC vectors, projected Hamiltonian and tangent
        # solve, plus a batch of eight Hamiltonian actions.
        k = r.dimension + 1
        words += k*ndet + 16*k*k + 24*n*n*ndet
    mb = words * 8e-6
    if mb > max_memory:
        raise MemoryError(f'small-system FIC response needs about {mb:.1f} MB for '
                          f'{ndet} correlated determinants (max_memory={max_memory} MB)')
    if n >= 64 or ci.size > 2000:
        raise NotImplementedError('FIC response requires <64 correlated orbitals '
                                  'and at most 2000 CAS determinants')


def _device(matrix, xp):
    if xp is np:
        return matrix
    from cupyx.scipy.sparse import csr_matrix
    return csr_matrix(matrix)


def _excitations(n, nelec):
    """Sparse E_pq = a^+_p a_q (alpha + beta) in C determinant order."""
    space = FullSpace(n, nelec)

    def link(k, table, key):
        src, dst, sign = table[key]
        return sparse.csr_matrix((sign, (dst, src)), shape=(k, k))

    alpha, beta = sparse.eye(space.na), sparse.eye(space.nb)
    return {pq: sparse.kron(link(space.na, space.la, pq), beta, format='csr')
            + sparse.kron(alpha, link(space.nb, space.lb, pq), format='csr')
            for pq in space.la}


def _patterns(space, sub):
    """Global p,q,r,s of E_pq E_rs for each external configuration and raw column."""
    patterns = []
    for name, idx, _, _ in sub.groups:
        ops, free = class_pattern(name)
        values = np.unravel_index(idx.T, space.shapes[name])
        coord = {lab: v + space.data.off[lab[1]] for lab, v in zip(free, values)}
        patterns.append(np.stack([coord[lab] for op in ops for lab in op[1:]], axis=-1))
    return np.concatenate(patterns, axis=1)


def _raw_map(links, embed, patterns):
    """Map CAS coefficients to raw vectors, compressed by external occupation."""
    n_ext, n_raw, _ = patterns.shape
    inner, rows, cols, weights, supports = {}, [], [], [], []
    for e, group in enumerate(patterns):
        rr, cc, vv = [], [], []
        for p, q, r, s in group:
            if (r, s) not in inner:
                inner[r, s] = links[r, s][:, embed]
            block = (links[p, q] @ inner[r, s]).tocoo()
            rr.append(block.row)
            cc.append(block.col)
            vv.append(block.data)
        addresses, loc = np.unique(np.concatenate(rr), return_inverse=True)
        supports.append(addresses)
        raw = np.repeat(np.arange(n_raw) + n_raw * e, [len(v) for v in rr])
        rows.append(raw * len(addresses) + loc)
        cols.extend(cc)
        weights.extend(vv)
    support = np.stack(supports)
    ij = np.concatenate(rows), np.concatenate(cols)
    matrix = sparse.csr_matrix((np.concatenate(weights), ij),
                               shape=(n_raw * support.size, len(embed)))
    return matrix, support


class _Metric:
    """One metric block, retaining its full raw map for the adjoint."""
    def __init__(self, matrix, support, raw, vals, vecs, keep, transform, x, xp):
        self.map = matrix
        self.support = xp.asarray(support)
        self.raw = raw
        self.transform = transform
        self.basis = transform.T @ raw
        self.coeff = (transform @ x).transpose(2, 0, 1)
        self.retained = xp.asarray(vecs[:, keep])
        self.removed = xp.asarray(vecs[:, ~keep])
        self.gaps = xp.asarray(vals[keep][None, :] - vals[~keep, None])
        _check_close(self.basis @ self.basis.swapaxes(-1, -2),
                     np.eye(transform.shape[1]), 'orthonormal contracted basis', 2e-7)

    def add_states(self, psi):
        psi[:, self.support] = (self.coeff @ self.raw).transpose(1, 0, 2)

    def _orthogonal(self, residual, tol):
        q = residual[:, self.support].transpose(1, 0, 2)
        proj = q @ self.basis.swapaxes(-1, -2)
        _check_close(proj, 0., 'projected residual', tol)
        return q - proj @ self.basis

    def _gradient(self, coeff, q):
        """2 <rho | (dB) x> through the raw maps and the metric cutoff."""
        direct = coeff.swapaxes(1, 2) @ q
        u, v = self.retained, self.removed
        if v.shape[1]:
            # Only discarded-kept mixing moves the retained projector.
            a = v.T @ self.raw @ direct.swapaxes(1, 2) @ u / self.gaps
            a = v @ a @ u.T
            direct += (a + a.swapaxes(1, 2)) @ self.raw
        return 2 * (self.map.T @ direct.ravel())

    def pullback(self, residual, gradient):
        """Accumulate the derivative of a perturbation series."""
        q = self._orthogonal(residual, 2e-7)
        for k in range(2, len(gradient)):
            gradient[k] += self._gradient(self.coeff[:, 1:k], q[:, k-1:0:-1])

    def stationary_gradient(self, residual, coordinates=None):
        """Derivative with the solved amplitudes or specified FIC coefficients."""
        q = self._orthogonal(residual[None], 2e-6)
        coeff = self.coeff[:, 1:2] if coordinates is None else (
            self.transform @ coordinates).T[:, None, :]
        return self._gradient(coeff, q)


def _blocks(r, links, embed, metric_tol, psi, x):
    """Build the raw maps in solver order, also checking wholly omitted blocks."""
    space = r._space
    xp, dims = space.data.xp, space.data.dims
    ci = psi[0, xp.asarray(embed)]
    at, margin, blocks = 0, np.inf, []
    for cls in space.C.CLASSES:
        if any(p not in space.shapes or 0 in space.shapes[p] for p in space.C.PATTERNS[cls]):
            continue
        for sub in space.C._subcases(cls, dims['a'], dims['c'], dims['v']):
            ne = sub.next
            if not ne:
                continue
            patterns = _patterns(space, sub)
            matrix, support = _raw_map(links, embed, patterns)
            nraw = patterns.shape[1]
            if not support.size:
                vals = np.zeros(nraw)
            else:
                matrix = _device(matrix, xp)
                raw = (matrix @ ci).reshape(ne, nraw, -1)
                vals, vecs = np.linalg.eigh(host(raw[0] @ raw[0].T))
            margin = min(margin, np.min(abs(vals - r.thresh)))
            if metric_tol is not None and margin <= metric_tol:
                raise ValueError(f'contracted metric near rank cutoff in {sub.name} '
                                 f'(margin {margin:.3g})')
            keep = vals > r.thresh
            nk = int(np.sum(keep))
            if not nk:
                continue
            _, transform, count = space.blocks[len(blocks)]
            if transform.shape != (nraw, nk) or count != ne:
                raise ArithmeticError('inconsistent metric rank in FIC response')
            xi = x[:, at:at + nk*ne].reshape(len(x), nk, ne)
            at += nk * ne
            block = _Metric(matrix, support, raw, vals, vecs, keep, transform, xi, xp)
            block.add_states(psi)
            blocks.append(block)
    if at != space.size:
        raise ArithmeticError('incomplete contracted space in FIC response')
    return blocks, margin


def _determinants(r, amplitudes, metric_tol):
    """Map amplitude rows to determinant vectors, keeping the CAS state in row 0."""
    data = r._space.data
    xp, dims, n = data.xp, data.dims, len(r._dm0)
    ci = data.string._half[()]
    ids, nelec = embed_ci(np.arange(1, ci.size + 1).reshape(ci.shape),
                          dims['c'], dims['a'], data.string.sp.nelec, n)
    embed = np.flatnonzero(ids)
    embed = embed[np.argsort(ids.ravel()[embed])]
    psi = xp.zeros((len(amplitudes), ids.size))
    psi[0, xp.asarray(embed)] = xp.asarray(ci.ravel())
    excitations = _excitations(n, nelec)
    blocks, margin = _blocks(r, excitations, embed, metric_tol, psi, amplitudes)
    return psi, excitations, embed, blocks, margin


def _state_vectors(r, amplitudes, metric_tol):
    """Reconstruct the states and their single-excitation images."""
    xp, n = r._space.data.xp, len(r._dm0)
    psi, excitations, embed, blocks, margin = _determinants(r, amplitudes, metric_tol)
    links = _device(sparse.vstack(list(excitations.values()), format='csr'), xp)
    del excitations
    q = (links @ psi.T).T.reshape(len(amplitudes), n, n, -1)
    return psi, q, links, embed, blocks, margin


def _action(xp, links, q, h, g):
    """H psi in terms of q[i,p,q,:] = E_pq psi[i]."""
    m, n, _, ndet = q.shape
    h1 = h - .5 * xp.einsum('pqqs->ps', g)
    y = h1.ravel() @ q.reshape(m, n*n, ndet)
    # The ERIs are symmetric within each pair, so E_qp = E_pq.T
    # can be used on the left without permuting g.
    gq = g.reshape(n*n, n*n) @ q.reshape(m, n*n, ndet)
    return y + .5 * (links.T @ gq.reshape(m, -1).T).T


def _divide(r, norms, array):
    """Divide the correlation numerator only by 1 + eta <y|y>."""
    if r.renormalize:
        for k in range(4, r.order+1):
            for j in range(2, k-1):
                array[k] -= norms[j] * array[k-j]


def _center(xp, transition, norms):
    """Return <y|O|y> - N <0|O|0> and <0|O|y> + <y|O|0>, by order."""
    m = len(transition)
    b = xp.zeros((m+1,) + transition.shape[2:])
    cross = xp.zeros_like(b)
    cross[1:m] = transition[0, 1:] + transition[1:, 0]
    for k in range(2, m+1):
        for i in range(1, k):
            b[k] += transition[i, k-i]
        b[k] -= norms[k] * transition[0, 0]
    return b, cross


def _residual(r, links, psi, q, active, inactive):
    """H|psi> and the external equation residual, before projection."""
    data = r._space.data
    xp, h, g = data.xp, data.tensors['h1'], data.eri
    f = h + _jk(xp, g, xp.asarray(r._dm0))
    hd, gd = xp.zeros_like(h), xp.zeros_like(g)
    for part in inactive:
        block = f[part, part]
        hd[part, part] = block if r._shared is None else xp.diag(xp.diag(block))
    hd[active, active] = data.tensors['h']
    gd[(active,)*4] = g[(active,)*4]
    hp = _action(xp, links, q, h, g)
    dp = _action(xp, links, q, hd, gd)
    _check_close(hp @ psi[0], np.r_[r._projected_ref, r.energies[2:]],
                 'reference and contracted energies')
    dp -= (dp[0] @ psi[0]) * psi
    _check_close(dp[0], 0., 'Dyall eigenvector')
    rho = dp.copy()
    rho[1:] += hp[:-1] - r._projected_ref * psi[:-1] - dp[:-1]
    if r.renormalize:
        for j in range(2, r.order-1):
            rho[j+1:] -= r.energies[j] * psi[1:-j]
    # The retained contracted subspace must be invariant under these
    # rotations, even when the partition itself depends on shared axes.
    for part in inactive:
        if q[:, part, part].shape[1] > 1:
            for k in range(2, r.order+1):
                rot = xp.einsum('ipqd,id->pq', q[1:k, part, part], rho[k-1:0:-1])
                _check_close(rot - rot.T, 0., 'intraspace rotation invariance', 2e-7)
    return hp, rho


@dataclass
class _Response:
    density: np.ndarray
    gap: float
    margin: float
    orbital_gap: float | None
    pair: np.ndarray | None
    weighted: np.ndarray | None
    fitting: object | None = None
    df_info: dict | None = None
    sa_info: dict | None = None


def _response(r, gap_tol, metric_tol, max_memory, reference, mc, pairs=False):
    pairs = pairs or reference != 'casci'
    averaged = reference in ('sa-casci', 'sa-casscf')
    if averaged:
        from electrolites import _mrpt_casscf as ensemble
        extra = ensemble.extra_mb(mc, fixed_orbitals=reference == 'sa-casci')
        if extra >= max_memory:
            raise MemoryError(f'state-average response needs about {extra:.1f} MB before FIC work')
        max_memory -= extra
    _check_size(r, max_memory, pairs, r.order)
    space, m, f = r._space, r.order, r.nfrozen
    data, n = space.data, len(r._dm0)
    xp, dims = data.xp, data.dims
    nc = dims['c']
    active = slice(nc, nc + dims['a'])
    inactive = slice(0, nc), slice(active.stop, n)
    ci = data.string._half[()]
    resolvent, gap = _resolvent(data, gap_tol)
    if space.size and float(abs(space.diag).min()) <= gap_tol:
        raise ValueError('near-zero retained Dyall gap in FIC-NEVPT response')
    x = _amplitudes(r) if space.size else xp.empty((m, 0))
    psi, q, links, embed, blocks, margin = _state_vectors(r, x, metric_tol)
    hp, rho = _residual(r, links, psi, q, active, inactive)

    norms = xp.zeros(m+1)
    for k in range(2, m+1):
        norms[k] = (psi[1:k] * psi[k-1:0:-1]).sum()
    one = (psi @ q.reshape(m*n*n, -1).T).reshape(m, m, n, n)
    _check_close(one[0, 0], r._dm0, 'CASCI density')
    b, cross = _center(xp, _sym(one), norms)
    delta = b[2:] - b[1:-1]
    cv = xp.zeros_like(delta)
    for part in inactive:
        block = delta[:, part, part]
        # Differentiate the target Fock in fixed external axes. The
        # response of the axes to the averaged Fock enters below.
        if r._shared is not None:
            block = block*xp.eye(block.shape[1])
        cv[:, part, part] = block

    # Adjoint with respect to the active CI at fixed one- and two-electron
    # integrals: connection, moving contraction and spin-averaged Fock.
    embed = xp.asarray(embed)
    grad = xp.zeros((m+1, ci.size))
    grad[2:] = 2 * hp[1:, embed]
    for block in blocks:
        block.pullback(rho, grad)
    ec = q[0, active, active][:, :, embed].reshape(-1, ci.size)
    df = _jk(xp, data.eri, cv)[:, active, active]
    grad[2:] += 2 * (df.reshape(m-1, -1) @ ec)
    _divide(r, norms, grad)
    z = -grad @ xp.asarray(resolvent)
    _check_close(z @ xp.asarray(ci.ravel()), 0., 'tangent CASCI normalization')
    ci_dm = _sym((z @ ec.T).reshape(m+1, dims['a'], dims['a']))

    dm = xp.zeros((m+1, n, n))
    dm[0] = one[0, 0]
    dm[2:] = b[1:-1] + cross[1:-1] + cv
    dm[2:, active, active] += delta[:, active, active]
    _divide(r, norms, dm)
    dm[:, active, active] += ci_dm
    density = np.zeros((m+1, n+f, n+f))
    density[0, :f, :f] = 2 * np.eye(f)
    density[:, f:, f:] = host(dm)
    orbital_gap = gamma = weighted = None
    if pairs:
        from electrolites._fic_nevpt_orbitals import _two_body
        gamma = _two_body(r, q, one, norms, delta, cv, z, embed, links, density)
    fit = info = ri = None
    if pairs and r._density_fit is not None:
        from electrolites._dcdcas_df import Fit
        from electrolites._mrpt_ri import check_fit
        if mc is not None and check_fit(mc, reference) is not r._density_fit:
            raise ValueError('the CAS reference and FIC-NEVPT energy must share one fit')
        info = {}
        fit = Fit(xp, r._density_fit, r.mo_coeff, info)
        _check_close(fit.g[(slice(f, None),)*4], data.eri, 'stored fitted ERIs')
    sa_info = None
    if reference != 'casci':
        fitted = None if fit is None else fit.g
        if averaged:
            orbital, orbital_gap, change, weighted, sa_info = ensemble.solve(
                r, mc, r.root, resolvent, gap, gap_tol, density, gamma, fitted,
                shared=r._shared, fixed_orbitals=reference == 'sa-casci')
        else:
            from electrolites._fic_nevpt_orbitals import orbital_response
            orbital, orbital_gap, change, weighted = orbital_response(
                r, mc, reference, resolvent, gap_tol, density, gamma, fitted_eri=fitted)
        density += orbital
        gamma += change
    if pairs and not np.all(np.isfinite(gamma)):
        raise ArithmeticError('nonfinite two-electron derivative')
    _check_close(density.trace(axis1=1, axis2=2)[1:], 0., 'density trace')
    _check_close(density[0].trace(), r._mol.nelectron, 'reference density trace')
    if fit is not None:
        ri = fit.derivative(xp.asarray(.5*gamma), info)
    return _Response(density, gap, margin, orbital_gap, gamma, weighted, ri, info, sa_info)


class RelaxedProperties(Properties):
    """Energy derivatives including CASCI and optional orbital response.

    Use `result.properties().relaxed()`. The spin-free, real symmetric
    one-electron operators act on the same orbitals as the energy. The
    derivative tracks an isolated root of the same spin. The returned
    densities include frozen orbitals. Root gaps are in hartree.
    """

    def __init__(self, result, gap_tol, metric_tol, max_memory, reference='casci', mc=None):
        super().__init__(result)
        if result._shared is not None:
            if reference not in ('sa-casci', 'sa-casscf'):
                raise ValueError("shared-diagonal response requires 'sa-casci' or 'sa-casscf'")
        elif reference not in ('casci', 'rhf', 'casscf', 'sa-casscf'):
            raise ValueError("reference must be 'casci', 'rhf', 'casscf' or 'sa-casscf'")
        if (reference == 'casci') != (mc is None):
            raise ValueError("provide the matching mc for orbital or state-average response only")
        for name, value in zip(('gap_tol', 'metric_tol', 'max_memory'),
                               (gap_tol, metric_tol, max_memory)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        self._options = gap_tol, metric_tol, max_memory, reference, mc
        self._cache = self._ri_parts = None

    def _response(self, pairs=False):
        if self._result._shared is not None:
            from electrolites._mrpt_casscf import ensemble_weights
            if not np.array_equal(ensemble_weights(self._options[-1]), self._result._shared.weights):
                raise ValueError('state weights changed after the shared-diagonal energy solve')
        if self._cache is None or (pairs and self._cache.pair is None):
            self._cache = _response(self._result, *self._options, pairs=pairs)
        return self._cache

    @property
    def casci_gap(self):
        """Distance to the nearest other CASCI root with the same spin."""
        return self._response().gap

    @property
    def metric_margin(self):
        """Smallest distance of a raw overlap eigenvalue to the rank cutoff."""
        return self._response().margin

    @property
    def sa_info(self):
        """Ensemble weights, electron sectors, CAS gaps and orbital residual."""
        info = self._response().sa_info
        if info is None:
            return None
        return {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in info.items()}

    @property
    def orbital_gap(self):
        """Smallest absolute orbital Hessian eigenvalue, or None at fixed orbitals."""
        return self._response().orbital_gap

    def make_rdm1(self, ao_repr=False, *, kind='dyall', by_order=False):
        """Relaxed one-body derivative by energy order or summed through m."""
        if kind != 'dyall':
            raise ValueError("only kind='dyall' is defined for relaxed energy derivatives")
        dm = self._response().density.copy()
        if not by_order:
            dm = dm.sum(axis=0)
        c = self._result.mo_coeff
        return c @ dm @ c.T if ao_repr else dm

    @property
    def df_info(self):
        """Fit dimensions, gap and consistency checks, or None for exact integrals."""
        if self._result._density_fit is None:
            return None
        return self._response(pairs=True).df_info.copy()

    def _fitting(self):
        if self._result._density_fit is None:
            raise ValueError('fitting derivatives require a density-fitted energy')
        return self._response(pairs=True).fitting

    def fitting_derivatives(self, *, by_order=False):
        """Raw dE/dB and dE/dV for (P|ij) and (P|Q), optionally by order."""
        fit = self._fitting()
        db, dv = fit.gamma, fit.lam
        if not by_order:
            db, dv = db.sum(0), dv.sum(0)
        return host(db).copy(), -.5*host(dv)

    def _nuclear_reference(self):
        from electrolites._fic_nevpt_nuclear import _reference
        r = self._result
        reference, mc = self._options[-2:]
        if reference == 'sa-casscf':
            from electrolites._mrpt_casscf import weights
            if not np.array_equal(weights(mc), self._response().sa_info['weights']):
                raise ValueError('the CASSCF state weights changed after the response solve')
        if r._density_fit is not None and mc is not None:
            from electrolites._mrpt_ri import check_fit
            if check_fit(mc, reference) is not r._density_fit:
                raise ValueError('the density fit changed after the energy solve')
        _reference(r._mol, reference, mc, fit=r._density_fit)

    def _fitting_terms(self):
        if self._ri_parts is None:
            mol = self._result._mol
            self._ri_parts = self._fitting().terms(mol, range(mol.natm))
        return self._ri_parts

    def fitting_gradient_components(self, *, by_order=False):
        """Primary, auxiliary and metric terms of the two-body gradient in Eh/bohr."""
        self._nuclear_reference()
        return {k: host(x if by_order else x.sum(0)).copy()
                for k, x in self._fitting_terms().items()}

    def nuclear_gradient(self, *, by_order=False, components=False):
        """Analytic Cartesian energy gradient in Eh/bohr for RHF or CASSCF.

        Return a host (natm, 3) array. With by_order=True, prepend an
        order axis (0 = reference including nuclei, 1 = zero). With
        components=True, return the one_body, two_body, pulay, nuclear
        and total arrays in a dictionary. Requires the matching, unchanged
        reference and a field-free all-electron point-nucleus Hamiltonian.
        See docs/M5_FIC_NEVPT_NUCLEAR.md for the orbital conventions.
        """
        from electrolites._fic_nevpt_nuclear import nuclear_gradient
        return nuclear_gradient(self, by_order=by_order, components=components)

    def eri_density(self, ao_repr=False, *, by_order=False):
        """Return Gamma for dE = Gamma : dg / 2 in chemists' ERI notation.

        The derivative is symmetrized over the eight real ERI permutations.
        It includes reference relaxation and the partition derivative. It
        is not the unsymmetrized wavefunction two-particle density matrix.
        """
        c = self._result.mo_coeff
        if ao_repr:
            copies = (self._result.order + 1) if by_order else 1
            if 3 * copies * max(c.shape)**4 * 8e-6 > self._options[2]:
                raise MemoryError('AO pair density transformation exceeds max_memory')
        gamma = self._response(pairs=True).pair
        if not by_order:
            gamma = gamma.sum(0)
        if ao_repr:
            return np.einsum('...pqrs,ip,jq,kr,ls->...ijkl', gamma, c, c, c, c,
                             optimize=True)
        return gamma.copy() if by_order else gamma

    def two_body(self, integrals, *, ao_repr=False, by_order=False):
        """Contract one real eightfold-symmetric ERI perturbation or a batch."""
        op = real_array(np, host(integrals), 'two-electron operator')
        n = self._result.mo_coeff.shape[0 if ao_repr else 1]
        if op.shape[-4:] != (n,)*4 or not all(
                np.allclose(op, other, atol=1e-11, rtol=1e-12) for other in (
                    op.swapaxes(-4, -3), op.swapaxes(-2, -1),
                    op.swapaxes(-4, -2).swapaxes(-3, -1))):
            raise ValueError(f'expected eightfold-symmetric operator(s) of shape (..., {n}, {n}, {n}, {n})')
        gamma = self.eri_density(ao_repr=ao_repr, by_order=by_order)
        return .5 * np.tensordot(gamma, op, axes=((-4, -3, -2, -1),)*2)

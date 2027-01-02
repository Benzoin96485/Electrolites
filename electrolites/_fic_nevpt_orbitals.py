"""Orbital adjoints for small-system FIC energies.

Each batch starts with the CAS reference. Later rows can be individual
perturbation orders or the complete correlation increment.
"""
import numpy as np
from pyscf import ao2mo, fci, scf

from electrolites._population import host
from electrolites.fic_nevpt_relax import _check_close, _divide, _jk, _sym


def _sym8(a):
    """Project onto real permutationally symmetric ERI variations."""
    a = _sym(a)
    a = .5 * (a + a.swapaxes(-4, -3))
    return .5 * (a + a.swapaxes(-4, -2).swapaxes(-3, -1))


def _mean_field(xp, d1, d2):
    """Coefficient of dg in d1 : (J_g(d2) - K_g(d2)/2), before symmetrization."""
    return (xp.einsum('...pq,rs->...pqrs', d1, d2)
            - .5 * xp.einsum('...pr,qs->...pqrs', d1, d2))


def _pair(xp, left, right, one):
    """<left|E_pq E_rs - delta_qr E_ps|right> before ERI symmetrization."""
    n = one.shape[-1]
    two = left.swapaxes(0, 1).reshape(n*n, -1) @ right.reshape(n*n, -1).T
    return two.reshape((n,)*4) - xp.einsum('qr,ps->pqrs', xp.eye(n), one)


def _two_body(r, q, one, norms, delta, cv, z, embed, links, density):
    """Spin-summed Gamma with dE = gamma:dh + 1/2 Gamma:dg at fixed orbitals."""
    data, m, f = r._space.data, r.order, r.nfrozen
    xp, n = data.xp, len(r._dm0)
    nc, na = data.dims['c'], data.dims['a']
    act = slice(nc, nc + na)

    # Active CASCI response includes the core potential in H_act.
    # Using an embedded z therefore also recovers the core-active pairs.
    g0 = _pair(xp, q[0], q[0], one[0, 0])
    b = xp.zeros((m+1,) + (n,)*4)
    gamma = xp.zeros_like(b)
    gamma[0] = g0
    for k in range(2, m+1):
        for i in range(1, k):
            b[k] += _pair(xp, q[i], q[k-i], one[i, k-i])
        b[k] -= norms[k] * g0
        gamma[k] = b[k-1] + 2 * _pair(xp, q[k-1], q[0], one[k-1, 0])
        gamma[(k,) + (act,)*4] += (b[k] - b[k-1])[(act,)*4]

    # Fixed-CI variations of the inactive Fock and the active core potential.
    dc = xp.zeros((n, n))
    dc[:nc, :nc] = 2 * xp.eye(nc)
    active = xp.zeros_like(delta)
    active[:, act, act] = delta[:, act, act]
    gamma[2:] += 2 * (_mean_field(xp, cv, xp.asarray(r._dm0))
                      + _mean_field(xp, active, dc))
    _divide(r, norms, gamma)
    psi_z = xp.zeros(q.shape[-1])
    for k in range(2, m+1):
        psi_z[embed] = z[k]
        qz = (links @ psi_z).reshape(n, n, -1)
        gamma[k] += _pair(xp, qz, q[0], q[0] @ psi_z)

    full = np.zeros((m+1,) + (n+f,)*4)
    full[(slice(None),) + (slice(f, None),)*4] = host(gamma)
    if f:
        df = np.zeros((n+f, n+f))
        df[:f, :f] = 2 * np.eye(f)
        correlated = density.copy()
        correlated[0] -= df
        full[0] += _mean_field(np, df, df)
        full += 2 * _mean_field(np, correlated, df)
    return _sym8(full)


def _weighted(h, g, d, gamma):
    """Half the coefficient of C' = C U before antisymmetrizing."""
    n = len(h)
    return h @ d + g.reshape(n, -1) @ gamma.reshape((-1, n, n**3)).swapaxes(1, 2)


def _orbital_gradient(h, g, d, gamma):
    """Antisymmetric coefficient of C' = C kappa on independent pairs."""
    a = _weighted(h, g, d, gamma)
    return 2 * (a - a.swapaxes(1, 2))


def _integrals(r, mc, fitted_eri=None):
    f, c = r.nfrozen, r.mo_coeff
    data = r._space.data
    if mc is None or mc.mol.nao != c.shape[0] or c.shape[1] != c.shape[0] or (
            mc.ncore != f + data.dims['c'] or mc.ncas != data.dims['a']
            or tuple(mc.nelecas) != tuple(data.string.sp.nelec)):
        raise ValueError('orbital response needs the matching complete CAS reference')
    s = mc.mol.intor_symmetric('int1e_ovlp')
    _check_close(c.T @ s @ c, np.eye(len(c)), 'orthonormal MO basis')
    h = c.T @ mc.get_hcore() @ c
    g = (ao2mo.full(mc.mol, c, compact=False).reshape((len(c),)*4)
         if fitted_eri is None else host(fitted_eri))
    df = np.zeros_like(h)
    df[:f, :f] = 2 * np.eye(f)
    gf = _jk(np, g, df)
    ef = mc.energy_nuc() + np.sum(df * (h + .5 * gf))
    _check_close(ef + r._projected_ref - r.e_ref, 0., 'reference frozen energy')
    _check_close((h + gf)[f:, f:], data.tensors['h1'], 'reference one-body integrals')
    _check_close(g[(slice(f, None),)*4], data.eri, 'reference two-body integrals')
    return h, g, s


def _rhf(r, mc, h, g, s, gradient, gap_tol, *, fit=None):
    """Eliminate canonical inter-subspace rotations, then solve adjoint CPHF."""
    mf, c = mc._scf, r.mo_coeff
    n = len(c)
    if not isinstance(mf, scf.hf.RHF) or mf.mol.spin or hasattr(mf, 'xc') or (
            getattr(mf, 'with_df', None) is not fit or not mf.converged
            or np.asarray(mf.mo_coeff).shape != c.shape or np.iscomplexobj(mf.mo_coeff)
            or not np.isin(mf.mo_occ, [0, 2]).all()):
        raise ValueError('orbital response requires a converged real closed-shell RHF reference')
    u = c.T @ s @ np.asarray(mf.mo_coeff)
    _check_close(u.T @ u, np.eye(n), 'RHF orbital overlap')
    _check_close(c.T @ mf.get_hcore() @ c, h, 'RHF core Hamiltonian')
    d = (u * mf.mo_occ) @ u.T
    f = u.T @ (h + _jk(np, g, d)) @ u
    eps = f.diagonal()
    if not np.allclose(f, np.diag(eps), atol=2e-8, rtol=0):
        raise ValueError('canonical RHF orbitals or tighter RHF convergence required')

    # Assign each canonical RHF orbital to a FIC subspace by its projector.
    sizes = (r.nfrozen, mc.ncore-r.nfrozen, mc.ncas, n-mc.ncore-mc.ncas)
    groups = np.repeat(np.arange(4), sizes)
    weight = np.stack([(u[groups == group]**2).sum(0) for group in range(4)])
    label = np.argmax(weight, axis=0)
    if (np.any(weight.max(0) < 1 - 1e-12) or np.any(mf.mo_occ[label < 2] != 2)
            or np.any(mf.mo_occ[label == 3] != 0)):
        raise ValueError('RHF orbitals must respect frozen/core/active/virtual subspaces')
    gmo = u.T @ gradient @ u
    ia = mf.mo_occ == 2
    a, i = np.where((~ia[:, None]) & ia[None, :])
    p, q = np.where(np.tril((label[:, None] != label[None, :])
                            & (ia[:, None] == ia[None, :]), k=-1))
    if np.min(abs(eps[p] - eps[q]), initial=np.inf) <= gap_tol:
        raise ValueError('near-degenerate same-occupation RHF orbitals across a selection boundary')
    if np.min(eps[a] - eps[i], initial=np.inf) <= gap_tol:
        raise ValueError('RHF occupied-virtual gap is inverted or too small')

    # CPHF for an orthonormal basis: delta D_ai = delta D_ia = 2 kappa_ai.
    dx = np.zeros((len(a), n, n))
    dx[np.arange(len(a)), a, i] = 2
    v = u.T @ _jk(np, g, u @ (dx + dx.transpose(0, 2, 1)) @ u.T) @ u
    hess = np.diag(eps[a] - eps[i]) + v[:, a, i].T
    # Canonical rotations inside equal-occupation blocks feel both the
    # external operator and the potential induced by occupied-virtual mixing.
    w = gmo[:, p, q] / (eps[q] - eps[p])
    source = gmo[:, a, i] + w @ v[:, p, q].T
    change = np.zeros_like(gradient)
    change[:, p, q] = w
    change[:, a, i], gap = _adjoint(hess, source, gap_tol, 'RHF')
    change = u @ _sym(change) @ u.T
    # The same adjoint multiplies an explicit perturbation of the Fock
    # matrix, whether it comes from dh or the potential G_dg(d_RHF).
    return change, gap, 2 * _sym8(_mean_field(np, change, d))


def _adjoint(hess, source, gap_tol, label):
    _check_close(hess, hess.T, f'{label} orbital Hessian', 1e-7)
    eig, vec = np.linalg.eigh(_sym(hess))
    gap = np.min(abs(eig), initial=np.inf)
    if gap <= gap_tol:
        raise ValueError(f'near-singular {label} orbital response (gap {gap:.3g} Eh)')
    return -((source @ vec) / eig) @ vec.T, gap


def _rotate(h, g, p, q):
    """Integral derivative for the independent rotation kappa[p,q]=1."""
    dh = np.zeros_like(h)
    dh[:, q] = h[:, p]
    dh[:, p] = -h[:, q]
    dg = np.zeros_like(g)
    dg[q] = g[p]
    dg[p] = -g[q]
    # Contributions from all four MO indices by permutational symmetry.
    return dh + dh.T, 4 * _sym8(dg)


def _core_selection(fock, gradient, frozen, gap_tol):
    """Adjoint of a canonical frozen/correlated core boundary."""
    nc = len(fock)
    # The energy solver already diagonalizes each of the two blocks.
    if np.max(abs(fock[:frozen, frozen:])) > 1e-8:
        raise ValueError('the frozen/correlated CASSCF split must be canonical for '
                         'the selected state Fock matrix')
    p, q = np.indices((nc-frozen, frozen))
    p += frozen
    eps = fock.diagonal()
    den = eps[q] - eps[p]
    if np.min(abs(den)) <= gap_tol:
        raise ValueError('near-degenerate orbitals across the CASSCF frozen core split')
    w = np.zeros_like(gradient)
    w[1:, p, q] = gradient[1:, p, q] / den
    return _sym(w)


def _casscf(r, mc, h, g, gradient, density, gamma, gap_tol, resolvent):
    """Schur complement of the active CI in the state-specific orbital Hessian."""
    from pyscf.mcscf.mc1step import CASSCF

    frozen = getattr(mc, 'frozen', None)
    if not isinstance(mc, CASSCF) or isinstance(mc.ci, (list, tuple)) or (
            getattr(mc, 'weights', None) is not None or not mc.converged
            or (frozen is not None and (not np.isscalar(frozen) or frozen != 0))
            or getattr(mc, 'internal_rotation', False)):
        raise ValueError('use a converged single-state CASSCF without constrained orbitals')
    nc, na, n = mc.ncore, mc.ncas, len(h)
    if np.max(abs(gradient[0])) > 1e-8:
        raise ValueError('CASSCF reference is not stationary for the selected CASCI state')
    act = slice(nc, nc + na)
    group = np.repeat(np.arange(3), [nc, na, n-nc-na])
    p, q = np.where(np.tril(group[:, None] != group[None, :], k=-1))
    core = np.zeros_like(h)
    core[:nc, :nc] = 2 * np.eye(nc)
    string = r._space.data.string
    ci = string._half[()]
    ec = string._right(('E',)).reshape(na*na, ci.size)

    def transition(source):
        """Active transition densities including the inactive core potential."""
        change = np.zeros_like(density)
        change[:, act, act] = _sym((source @ ec.T).reshape(len(source), na, na))
        pair = 2 * _mean_field(np, change, core)
        for i in range(1, len(source)):
            d1, d2 = fci.direct_spin1.trans_rdm12(
                source[i].reshape(ci.shape), ci, na, mc.nelecas)
            _check_close(_sym(d1), change[i, act, act], 'CASSCF CI transition density')
            pair[(i,) + (act,)*4] += d2
        return change, pair

    # A partial freeze makes rotations within the inactive core observable.
    # Eliminate them before forming the source on nonredundant rotations.
    split = 0 < r.nfrozen < nc
    if split:
        fc = h + _jk(np, g, density[0])
        w = _core_selection(fc[:nc, :nc], gradient, r.nfrozen, gap_tol)
        # The selection Fock matrix changes explicitly and through the
        # CI response. The latter is driven by the active block of G(w).
        fci_source = _jk(np, g, w)[:, act, act].reshape(len(w), -1) @ ec
        boundary, boundary_pair = transition(-2 * fci_source @ resolvent)
        boundary += w
        boundary_pair = _sym8(boundary_pair + 2 * _mean_field(np, w, density[0]))
        gradient += _orbital_gradient(h, g, boundary, boundary_pair)
        _check_close(gradient[:, :nc, :nc], 0., 'inactive rotation cancellation', 2e-7)

    mx = np.zeros((ci.size, len(p)))
    hess = np.zeros((len(p), len(p)))
    for j, (x, y) in enumerate(zip(p, q)):
        dh, dg = _rotate(h, g, x, y)
        hess[:, j] = _orbital_gradient(dh, dg, density[:1], gamma[:1])[0, p, q]
        da = (dh + _jk(np, dg, core))[act, act]
        mx[:, j] = string.sp.apply_2e(da, dg[(act,)*4], ci).ravel()
    # First eliminate delta c = -R (M kappa + O_act c), preserving spin.
    # The derivative of the orbital gradient with respect to c is 2 M^T.
    hess -= 2 * mx.T @ resolvent @ mx
    source = gradient[:, p, q].copy()
    source[0] = 0.  # Stationary reference. Do not amplify residual solver noise.
    adj, gap = _adjoint(hess, source, gap_tol, 'CASSCF')
    k = np.zeros_like(density)
    k[:, p, q] = adj
    k[:, q, p] = -adj
    change, pair = transition(-2 * adj @ mx.T @ resolvent)
    change += k @ density[0] - density[0] @ k
    pair += 4 * np.einsum('ipt,tqrs->ipqrs', k, gamma[0])
    if split:
        change += boundary
        pair += boundary_pair
    return change, gap, _sym8(pair)


def orbital_response(r, mc, reference, resolvent, gap_tol, density, gamma, *, fitted_eri=None):
    """A fitted caller supplies the verified MO integrals of the common fit."""
    h, g, s = _integrals(r, mc, fitted_eri)
    weighted = _weighted(h, g, density, gamma)
    gradient = 2 * (weighted - weighted.swapaxes(1, 2))
    for part in (slice(0, r.nfrozen), slice(r.nfrozen, mc.ncore),
                 slice(mc.ncore, mc.ncore + mc.ncas), slice(mc.ncore + mc.ncas, None)):
        _check_close(gradient[:, part, part], 0., 'orbital gauge invariance', 2e-7)
    if reference == 'casscf':
        dm, gap, pair = _casscf(r, mc, h, g, gradient, density, gamma, gap_tol, resolvent)
    else:
        fit = None if fitted_eri is None else mc.with_df
        dm, gap, pair = _rhf(r, mc, h, g, s, gradient, gap_tol, fit=fit)
    # Preserve the relaxed overlap multiplier without keeping or rebuilding g.
    return dm, gap, pair, weighted + _weighted(h, g, dm, pair)

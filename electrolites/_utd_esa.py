"""Spin-conserving unrestricted ESA as a quadratic TD density response.

Each of the two spin projectors is idempotent independently. Coulomb
and XC derivatives couple their mixed-frequency orbital responses.
See docs/M3_UTD_ESA.md for spin amplitudes, signs and validation.
"""
import numpy as np

from . import _td_esa, _td_grid, _td_response, _utd
from ._population import array_module, host


def validate(td, no, nmo, pole_tol, block_size):
    _td_esa._controls(pole_tol, block_size)
    mf = td._scf
    xp = array_module(mf.mo_coeff[0])
    windows = _utd._all_windows(mf)
    e, x, y = _utd._existing(td, windows, False, xp)
    if (not bool(xp.allclose(x @ x.T-y @ y.T, xp.eye(len(e)), atol=1.e-6, rtol=0.))
            or not bool(xp.allclose(x @ y.T-y @ x.T, 0., atol=1.e-6, rtol=0.))):
        raise ValueError('alpha and beta amplitudes violate the joint X,Y normalization')
    # One joint X^2 - Y^2 metric. Do not normalize individual spins.
    r = xp.zeros((2, len(e), nmo, nmo))
    offset = 0
    for s, (n, w) in enumerate(zip(no, windows, strict=True)):
        sl = slice(offset, offset+w.size)
        r[s, :, n:, :n] = x[:, sl].reshape(-1, *w.shape).swapaxes(1, 2)
        r[s, :, :n, n:] = y[:, sl].reshape(-1, *w.shape)
        offset += w.size
    return e, r


def _integrals(mf, omega, xp, exchange):
    """Conventional J(pq,rs) and optionally K(pq,rs) = (pr|qs)."""
    from pyscf import ao2mo

    nao = mf.mol.nao
    eri = getattr(mf, '_eri', None)
    if eri is None or omega:
        with mf.mol.with_range_coulomb(omega):
            eri = mf.mol.intor('int2e_sph', aosym='s8')
    eri = xp.asarray(ao2mo.restore(1, host(eri), nao))
    k = eri.swapaxes(1, 2).reshape(nao**2, -1) if exchange else None
    return eri.reshape(nao**2, -1), k


def _potential(mf, c, xp, kernels=None):
    """Both nonsymmetric spin MO potentials due to the two AO densities."""
    coeff = c[:, None]
    transpose = coeff.swapaxes(-2, -1)
    if kernels is None:
        response = mf.gen_response(hermi=0)
    else:
        # For UHF the two bounded AO tensors already contain the
        # complete Fock derivative. Use the same tensors for all lines.
        j, k = kernels

        def response(dm):
            d = dm.reshape(2, dm.shape[1], -1)
            return ((d[0]+d[1]) @ j.T - d @ k.T).reshape(dm.shape)

    def evaluate(dm):
        out = xp.empty_like(dm)
        for start in range(0, dm.shape[1], 32):
            sl = slice(start, start+32)
            f = response(coeff @ dm[:, sl] @ transpose)
            out[:, sl] = transpose @ xp.asarray(f) @ coeff
        return out
    return evaluate


def _blocks(u, no, xp):
    """Flatten VO and transposed OV in (spin, virtual, occupied) order."""
    rows = u.shape[1]
    x = xp.hstack([m[:, n:, :n].reshape(rows, -1) for m, n in zip(u, no)])
    y = xp.hstack([m[:, :n, n:].swapaxes(1, 2).reshape(rows, -1) for m, n in zip(u, no)])
    return x, y


def _directional(response, gap, no, nmo, xp):
    """Full spin-conserving A,B, including roots omitted by the user."""
    a = xp.diag(gap)
    b = xp.empty_like(a)
    offset = 0
    for s, n in enumerate(no):
        count = n*(nmo-n)
        for start in range(0, count, 32):
            length = min(32, count-start)
            u = xp.zeros((2, length, nmo, nmo))
            k = xp.arange(length)
            u[s, k, n+(start+k)//n, (start+k) % n] = 1.
            x, y = _blocks(response(u), no, xp)
            sl = slice(offset+start, offset+start+length)
            a[sl] += x
            b[sl] = y
        offset += count
    return a, b


def _in_core(mf, count, size, xp):
    """Bound the optional AO pair and grid workspaces separately from A and B."""
    nao = mf.mol.nao
    # Allow five copies of up to five density variables per orbital
    # pair. The ERI buffers are released before grid quadrature begins.
    grid = 25*size*count if hasattr(mf, 'xc') else 0
    work = 8*max(4*nao**4+3*nao**2*count, grid)
    if work > min(512*1024**2, .25*mf.max_memory*1e6):
        return False
    if xp is not np:
        from gpu4pyscf.lib.cupy_helper import get_avail_mem
        return work < .25*get_avail_mem()
    return True


def _matrices(mf, c, no, gap, exchange, xp, kernels):
    """In-core Coulomb and exact exchange blocks in (spin,a,i) order."""
    nao = c.shape[1]
    pairs = [xp.einsum('pa,qi->aipq', m[:, n:], m[:, :n]).reshape(-1, nao**2)
             for m, n in zip(c, no)]
    p = xp.vstack(pairs)
    if kernels is None:
        coulomb, kernel = _integrals(mf, 0., xp, any(w == 0. for _, w in exchange))
    else:
        coulomb, kernel = kernels
    direct = p @ coulomb @ p.T
    a = direct + xp.diag(gap)
    b = direct.copy()
    for factor, omega in exchange:
        if omega:
            coulomb, kernel = _integrals(mf, omega, xp, True)
        # K_A(ai,bj)=(ab|ij). K_B(ai,bj)=(aj|bi).
        offset = 0
        for pair, n in zip(pairs, no):
            d = len(pair)
            sl = slice(offset, offset+d)
            a[sl, sl] -= factor*(pair @ kernel @ pair.T)
            j = pair @ coulomb @ pair.T if omega else direct[sl, sl]
            b[sl, sl] -= factor*j.reshape(d//n, n, d//n, n).swapaxes(1, 3).reshape(d, d)
            offset += d
    return a, b


def _add_fxc(ab, ov, kind, f, xp):
    """The local kernel acts identically on VO and OV transition products."""
    def pairs(o, v):
        p = [v[0, :, :, None]*o[0, :, None, :]]
        for dv, do in zip(v[1:], o[1:]):
            p.append(dv[:, :, None]*o[0, :, None, :]+v[0, :, :, None]*do[:, None, :])
        if kind == 'MGGA':
            p.append(.5*xp.einsum('kga,kgi->gai', v[1:], o[1:]))
        return xp.stack(p, axis=1).reshape(len(o[0]), len(p), -1)
    blocks = [pairs(o, v) for o, v in ov]
    slices = (slice(None, blocks[0].shape[2]), slice(blocks[0].shape[2], None))
    for s, p in enumerate(blocks):
        for t in range(s, 2):
            q = f[s, :, t].transpose(2, 0, 1) @ blocks[t]
            m = p.reshape(-1, p.shape[2]).T @ q.reshape(-1, q.shape[2])
            for a in ab:
                a[slices[s], slices[t]] += m
                if s != t:
                    a[slices[t], slices[s]] += m.T


def _kxc(mf, kind, c, r, i, j, no, size, xp, ab=None):
    """Mixed Vxc derivative with three distinct spin indices on one grid."""
    occ = [m[:, :n] for m, n in zip(c, no)]
    vir = [m[:, n:] for m, n in zip(c, no)]
    ground = [o @ o.T for o in occ]
    xy = [u[:, n:, :n]+u[:, :n, n:].swapaxes(1, 2) for u, n in zip(r, no)]
    out = [xp.zeros((len(i), *a.shape[1:])) for a in xy]
    for coords, w, _, _ in _td_grid._blocks(mf, xp, size, False):
        ao = _td_grid._ao(mf, coords, int(kind != 'LDA'), xp)
        rho = xp.stack([_td_grid._density(ao, d, kind, xp) for d in ground])
        raw = rho[:, 0] if kind == 'LDA' else rho
        f, k = mf._numint.eval_xc_eff(mf.xc, raw, deriv=3, xctype=kind, spin=1)[2:4]
        # The local response of a mode and its transpose are identical.
        ov = [(ao @ o, ao @ v) for o, v in zip(occ, vir)]
        if ab is not None:
            _add_fxc(ab, ov, kind, f*w, xp)
        p = xp.concatenate([_td_esa._orbital_products(o, v, a, kind, xp)
                            for (o, v), a in zip(ov, xy)], axis=1)
        nv = rho.shape[1]
        k = k.reshape((2*nv,)*3 + (len(w),))
        for start in range(0, len(i), 16):
            sl = slice(start, start+16)
            tmp = xp.einsum('ijkg,nkg->nijg', k, p[j[sl]])
            u = xp.einsum('nijg,njg->nig', tmp, p[i[sl]])
            for s, (o, v) in enumerate(ov):
                out[s][sl] += _td_esa._project(o, v, w*u[:, s*nv:(s+1)*nv])
    if not all(bool(xp.isfinite(m).all()) for m in out):
        raise RuntimeError('nonfinite spin XC derivative in quadratic response')
    return out


def density(td, no, e, r, i, j, method, root_tol, pole_tol, block_size):
    """Return the alpha and beta AO matrices ordered for Tr(O D_ij)."""
    mf = td._scf
    xp = array_module(r)
    c = xp.stack(tuple(mf.mo_coeff))
    nmo = c.shape[2]
    if not bool(xp.allclose(c.swapaxes(1, 2) @ xp.asarray(mf.get_ovlp()) @ c,
                            xp.eye(nmo), atol=1.e-7, rtol=0.)):
        raise ValueError('expected orthonormal unrestricted reference orbitals')
    energies = xp.stack(tuple(mf.mo_energy))
    if (energies.shape != (2, nmo) or energies.dtype.kind != 'f'
            or not bool(xp.isfinite(energies).all())):
        raise ValueError('expected finite real orbital energies for both spins')
    gap = xp.concatenate([(eps[n:, None]-eps[:n]).ravel() for eps, n in zip(energies, no)])
    if not bool(xp.all(gap > 0)):
        raise ValueError('a positive orbital gap is required for each spin')
    kernels = None
    if method == 'quadratic':
        kind, exchange = _td_response._functional(mf)
        incore = _in_core(mf, gap.size, block_size, xp)
        if incore and kind is None:
            kernels = _integrals(mf, 0., xp, True)
    response = _potential(mf, c, xp, kernels)
    g = response(r)
    x, y = _blocks(r, no, xp)
    gx, gy = _blocks(g, no, xp)
    w = xp.asarray(e)[:, None]
    rx, ry = (gap-w)*x+gx, (gap+w)*y+gy
    error = host(xp.maximum(abs(rx).max(axis=1), abs(ry).max(axis=1)))
    if not np.all(error <= root_tol):
        raise ValueError(f'full TD eigenvector residual {error.max():.3g} exceeds root_tol')

    ia, ja = xp.asarray(i), xp.asarray(j)
    left, right = r[:, ia].swapaxes(-2, -1), r[:, ja]
    h = left @ right + right @ left
    overlaps = []
    for s, n in enumerate(no):
        h[s, :, :n, :n] *= -1
        u = left[s, :, :n, n:]*right[s, :, n:, :n].swapaxes(1, 2)
        v = left[s, :, n:, :n]*right[s, :, :n, n:].swapaxes(1, 2)
        overlaps.append((u-v.swapaxes(1, 2)).sum(axis=(1, 2)))
    info = dict(root_residual=error, spin_overlap=host(xp.stack(overlaps, axis=1)))
    if method == 'quadratic':
        delta = xp.asarray(e[j]-e[i])
        if incore:
            a, b = _matrices(mf, c, no, gap, exchange, xp, kernels)
        else:
            a, b = _directional(response, gap, no, nmo, xp)
        info['response_builder'] = 'in-core' if incore else 'directional'
        if kind:
            k = _kxc(mf, kind, c, r, ia, ja, no, block_size, xp, (a, b) if incore else None)
        if incore:
            # The independently evaluated spin response must agree with
            # both explicit matrix actions on every supplied mode.
            check = xp.maximum(abs(x @ a+y @ b-gap*x-gx).max(axis=1),
                               abs(y @ a+x @ b-gap*y-gy).max(axis=1))
            info['matrix_residual'] = host(check)
            if not np.all(info['matrix_residual'] < 1.e-8):
                raise RuntimeError('in-core A,B matrices disagree with the spin response')
        spectrum, poles = _td_esa._resolvent(a, b, delta, i, j, pole_tol, xp, 'spin-conserving')
        info.update(poles)
        f = response(h)
        if kind:
            for s, n in enumerate(no):
                f[s, :, n:, :n] += k[s]
                f[s, :, :n, n:] += k[s].swapaxes(1, 2)
        ga, gb = g[:, ia].swapaxes(-2, -1), g[:, ja]
        q = ga @ right - right @ ga + gb @ left - left @ gb
        qx, qy = _blocks(q, no, xp)
        fx, fy = _blocks(f, no, xp)
        x, y, residual = _td_esa._solve(spectrum, -qx-fx, qy-fy, delta, xp)
        offset = 0
        for s, n in enumerate(no):
            sl = slice(offset, offset+n*(nmo-n))
            h[s, :, n:, :n] = x[:, sl].reshape(len(i), nmo-n, n)
            h[s, :, :n, n:] = y[:, sl].reshape(len(i), nmo-n, n).swapaxes(1, 2)
            offset += n*(nmo-n)
        info['response_residual'] = residual
    return c[:, None] @ h @ c[:, None].swapaxes(-2, -1), info

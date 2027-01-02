"""Relaxed MP2 dipole response at real or imaginary frequency (D04).

The orbitals follow TDHF. The doubles follow the time-dependent MP2
quasienergy Lagrangian of Christiansen, Jørgensen and Hättig (1998),
Eq. (5.88). The zero-frequency limit is the MP2 energy derivative.
See docs/M3_MP2_DYNAMIC.md for the conventions and pole restrictions.
"""
import numpy as np

from . import mp2_polar as static
from ._polar_response import _channels, _project
from ._population import host
from .mp2_polar import _comm, _dot
from .multipole import _frequency

__all__ = ['polarizability']

_POLE = 1.e-9  # Eh, guard on explicit shifted denominators


def _frequencies(freq):
    a = np.asarray(freq, dtype=object)
    if a.ndim > 1 or not a.size:
        raise ValueError('expected a frequency or a nonempty vector of frequencies')
    return [_frequency(v) for v in a.reshape(-1)], a.ndim == 0


def _check_gaps(st, freqs):
    if not any(gap.size for gap in st.orbitals[2]):
        raise ValueError('no occupied-virtual orbital pairs')
    for s in st.spins:
        gap = st.orbitals[2][s]
        if not bool(st.xp.all(st.xp.isfinite(gap) & (gap > 0))):
            raise ValueError('positive finite occupied-virtual gaps required')
        if len(st.fro[s]) and len(st.act[s]):
            separation = abs(st.e[s][st.fro[s]][:, None]-st.ea[s])
            if float(separation.min()) < 1.e-3:
                raise ValueError('degenerate frozen and active occupied orbitals')
            for f in freqs:
                if not f.imag and float(abs(separation-abs(f)).min()) < _POLE:
                    raise ValueError('frequency at a frozen-active orbital pole')


def _explicit(st):
    """Build once for small systems. Direct GPU JK has a higher per-call cost."""
    limit = 48 if st.xp is np else 256
    if st.xp is np and st.kind != 'HF':
        # A frequency sweep amortizes the cost of building the KS kernel
        # blocks over distinct channel solves, including the current kernel.
        limit *= min(st.nfreq, 4)
    return sum(x.size for x in st.orbitals[2]) <= limit


def _dense_channels(st, rhs, freq, *, solution_only=False):
    """Explicit small TDHF system. Check both the pole and the true residual."""
    xp = st.xp
    gaps = st.orbitals[2]
    m = rhs.shape[1]
    kernel = st.response_ref.gen_response(hermi=0)

    def unpack(x):
        start = 0
        for gap in gaps:
            yield x[:, start:start+gap.size].reshape(len(x), *gap.shape)
            start += gap.size

    def potential(x, y=None):
        d = [st.fac*(v @ a @ o.T) for v, o, a in zip(st.cv, st.co, unpack(x))]
        if y is not None:
            for dm, v, o, a in zip(d, st.cv, st.co, unpack(y)):
                dm += st.fac*(o @ a.swapaxes(-1, -2) @ v.T)
        if st.restricted:
            return xp.asarray(kernel(d[0]))[None]
        return xp.asarray(kernel(xp.stack(d)))

    def project(g):
        return xp.hstack([(v.T @ a @ o).reshape(len(a), -1)
                          for v, o, a in zip(st.cv, st.co, g)])

    if not hasattr(st, 'tdhf_blocks'):
        even, odd = xp.empty((m, m)), xp.empty((m, m))
        for p in range(0, m, 24):
            q = min(m, p+24)
            g = potential(xp.eye(q-p, m, k=p))
            a, b = project(g), project(g.swapaxes(-1, -2))
            even[:, p:q], odd[:, p:q] = (a+b).T, (a-b).T
        diag = xp.diag(xp.concatenate([x.ravel() for x in gaps]))
        st.tdhf_blocks = even+diag, odd+diag

    even, odd = st.tdhf_blocks
    if freq:
        shift = abs(freq)*xp.eye(m)
        top = xp.hstack((even, shift if freq.imag else -shift))
        matrix = xp.vstack((top, xp.hstack((-shift, odd))))
        source = -xp.hstack((rhs, xp.zeros_like(rhs)))
    else:
        matrix, source = even, -rhs
    if float(xp.linalg.svd(matrix, compute_uv=False)[-1]) < _POLE:
        model = 'a TDHF' if st.kind == 'HF' else 'an adiabatic KS'
        raise ValueError(f'frequency at {model} pole')
    z = xp.linalg.solve(matrix, source.T).T
    residual = float(abs(z @ matrix.T-source).max())
    if not np.isfinite(residual) or residual > max(1.e-7, 20*st.tol):
        raise RuntimeError(f'unconverged dense TDHF solve (residual {residual:.3g})')
    u, v = xp.split(z, 2, axis=1) if freq else (z, xp.zeros_like(z))
    if solution_only:
        return list(unpack(u)), residual
    return dict(us=list(unpack(u)), v1=potential(u+v, u-v), residual=residual)


def _dense_z(st, rhs):
    packed = st.xp.hstack([a.reshape(1, -1) for a in rhs])
    return _dense_channels(st, packed, 0., solution_only=True)


def _tdhf(st, rhs, freq):
    if _explicit(st) or hasattr(st, 'tdhf_blocks'):
        return _dense_channels(st, rhs, freq)
    try:
        return _channels(st.response_ref, rhs, st.orbitals, st.xp, st.tol, st.max_cycle, freq,
                         orbitals=True)
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        if rhs.shape[1] > 384 or (isinstance(exc, RuntimeError)
                                  and 'unconverged electric response' not in str(exc)):
            raise
        return _dense_channels(st, rhs, freq)


def _orbitals(st, r, freq):
    """Return even and stripped odd components X, h and the SCF response.

    With z = a*w, a = 1 or i and sig = a*a, the +z rotation is X_e+a X_o.
    X_e is antisymmetric and X_o symmetric. Transposition gives the other
    harmonic with an extra minus sign on the rotation only.
    """
    xp, w, sig = st.xp, abs(freq), -1 if freq.imag else 1
    rhs = _project(r, st.orbitals, xp)
    response = _tdhf(st, rhs, freq)
    u = response['us']
    alpha = -2*st.fac*host(rhs @ xp.hstack([a.reshape(3, -1) for a in u]).T)
    xs, hs = [], []
    for s in st.spins:
        n, a, f, c = st.nocc[s], st.act[s], st.fro[s], st.mo[s]
        h = c.T @ (r+response['v1'][s]) @ c
        even = .5*(h+h.swapaxes(1, 2))
        odd = .5*(h-h.swapaxes(1, 2))
        xe, xo = xp.zeros_like(h), xp.zeros_like(h)
        xe[:, n:, :n] = u[s]
        # Reconstruct the second TDHF channel from its unshifted diagonal
        # equation. Never divide by frequency or a shifted orbital gap.
        if w:
            xo[:, n:, :n] = (w*u[s]-odd[:, n:, :n])/st.orbitals[2][s]
        if len(a) and len(f):
            gap = st.e[s][f][:, None]-st.ea[s]
            ix = np.ix_(range(3), f, a)
            # The frozen-active block of U† F U - i U† dU/dt vanishes.
            denom = gap*gap - sig*w*w
            xe[ix] = -(gap*even[ix]+sig*w*odd[ix])/denom
            xo[ix] = -(gap*odd[ix]+w*even[ix])/denom
        xs.append((xe-xe.swapaxes(1, 2), xo+xo.swapaxes(1, 2)))
        hs.append((even, odd))
    return xs, hs, alpha, response['residual']


def _orbital_terms(st, fit, relaxed, g, xs, hs, w, sig):
    """Second-order products at stationary amplitudes, plus first-order B."""
    xp = st.xp
    out, b1 = np.zeros((3, 3)), []
    for s in st.spins:
        n, c, a = st.nocc[s], st.mo[s], st.act[s]
        occ = xp.diag(xp.asarray(np.arange(st.nmo[s]) < n, dtype=float))
        f0, half = xp.diag(st.e[s]), relaxed.half[s]
        terms = []
        for part in range(2 if w else 1):
            # x^(-) x^(+) has weight -sig for the odd channel. For one
            # index on each side of an integral, transposition reverses it.
            weight = -sig if part else 1
            side = -1 if part else 1
            x, h = xs[s][part], hs[s][part]
            first = [fit(c @ k[:, a], c) for k in x]
            terms.append(xp.stack([b[:, n:]+side*(k[:, n:].T @ half) for b, k in zip(first, x)]))
            cross = [xp.einsum('irP,iaP->ra', b, relaxed.gamma[s], optimize=True)
                     for b in first]
            del first
            dn = _comm(x, occ)
            # Include the orbital connection in the mixed derivative of
            # U† F U - i U† dU/dt. Its coefficient is fixed by the BCH series.
            conn = _comm(f0, x) - (w if part else sig*w)*xs[s][1-part]
            for i in range(3):
                for j in range(i+1):
                    u2 = .5*(x[i] @ x[j]+x[j] @ x[i])
                    y = _dot(u2, relaxed.grad[s], xp)
                    y += side*(_dot(x[j][:, n:], cross[i], xp)
                               + _dot(x[i][:, n:], cross[j], xp))
                    f2 = _comm(h[i], x[j])+_comm(h[j], x[i])
                    f2 += .5*(_comm(conn[i], x[j])+_comm(conn[j], x[i]))
                    y += _dot(relaxed.dm[s], f2, xp)
                    d2 = _comm(dn[i], x[j])+_comm(dn[j], x[i])
                    y -= .5*st.fac*_dot(g[s], d2, xp)
                    out[i, j] += weight*y
        b1.append(terms)
    return out+np.tril(out, -1).T, b1


def _source(pair, b, db, foo, fvv, p, q):
    """Right driving term K' - Delta' t. Occupied generators act transposed."""
    s, r, xp = pair.s, pair.r, pair.xp
    no, nv, mo, mv = pair.shape
    naux = b[s].shape[-1]
    n, tb = q-p, pair.t[p:q]
    out = xp.empty((3, *tb.shape))
    for i in range(3):
        k = (db[s][i, p:q].reshape(-1, naux) @ b[r].reshape(-1, naux).T
             + b[s][p:q].reshape(-1, naux) @ db[r][i].reshape(-1, naux).T)
        k = k.reshape(tb.shape)
        k -= (foo[s][i].T[p:q] @ pair.t.reshape(no, -1)).reshape(tb.shape)
        k += (fvv[s][i] @ tb.reshape(n, nv, -1)).reshape(tb.shape)
        k -= foo[r][i].T @ tb
        k += tb @ fvv[r][i].T
        out[i] = k
    return out


def _pair_terms(pair, b, fields, w, sig):
    """Block both harmonics of the doubles equation over the first hole."""
    s, r, xp = pair.s, pair.r, pair.xp
    no, nv, mo, mv = pair.shape
    naux = b[s].shape[-1]
    same_spin_only = s == r and pair.direct == pair.exchange
    product, response = xp.zeros((3, 3)), xp.zeros((3, 3))
    residual = 0.
    if same_spin_only and min(no, nv) == 1:
        return np.zeros((3, 3)), np.zeros((3, 3)), residual
    for p, q in pair.blocks(3*len(fields)):
        delta = pair.gap(p, q)
        if w and sig == 1:
            near = abs(delta+w) < _POLE
            if bool(near.any()):
                if same_spin_only:
                    # Repeated equal-spin indices have identically zero
                    # antisymmetrized source and no response pole.
                    allowed_i = xp.arange(p, q)[:, None] != xp.arange(mo)
                    allowed_a = xp.arange(nv)[:, None] != xp.arange(mv)
                    if bool((near & allowed_i[:, None, :, None] & allowed_a[None, :, None]).any()):
                        raise ValueError('frequency at an MP2 doubles pole')
                    delta = xp.where(near, -w-1., delta)
                else:
                    raise ValueError('frequency at an MP2 doubles pole')
        tt = pair.tilde(pair.t[p:q]).reshape(-1, mo*mv)
        sources = []
        for part, (db, foo, fvv) in enumerate(fields):
            left = db[s][:, p:q].reshape(3, -1)
            right = (tt @ db[r].reshape(3, -1, naux)).reshape(3, -1)
            product += (-sig if part else 1)*(left @ right.T)
            sources.append(_source(pair, b, db, foo, fvv, p, q))
        we = sources[0]
        if w:
            wo = sources[1]
            denom = delta*delta - sig*w*w
            te = (delta*we - sig*w*wo)/denom
            to = (delta*wo - w*we)/denom
            residual = max(residual, float(abs(delta*te+sig*w*to-we).max()),
                           float(abs(delta*to+w*te-wo).max()))
            channels = [(te, we, 1.), (to, wo, sig)]
        else:
            te = we/delta
            residual = max(residual, float(abs(delta*te-we).max()))
            channels = [(te, we, 1.)]
        for t, source, factor in channels:
            scaled = xp.stack([pair.tilde(row) for row in t]).reshape(3, -1)
            response += 2*factor*(scaled @ source.reshape(3, -1).T)
    return 2*host(product+product.T), host(response), residual


def _response(st, fit, relaxed, g, r, freq):
    xs, hs, alpha, residual = _orbitals(st, r, freq)
    w, sig = abs(freq), -1 if freq.imag else 1
    fixed, b1 = _orbital_terms(st, fit, relaxed, g, xs, hs, w, sig)
    extra = {}
    if st.kind != 'HF':
        extra = st.response_ref.mixed(st, xs, relaxed.dm, w, sig)
        fixed -= sum(extra.values())
    fields = []
    for part in range(2 if w else 1):
        # No rotations within the active occupied or virtual subspace.
        foo = [h[part][(slice(None),)+np.ix_(a, a)] for h, a in zip(hs, st.act)]
        fvv = [h[part][:, n:, n:] for h, n in zip(hs, st.nocc)]
        fields.append(([b[part] for b in b1], foo, fvv))
    amp = np.zeros_like(fixed)
    amp_residual = 0.
    for pair in relaxed.pairs:
        product, response, err = _pair_terms(pair, relaxed.b, fields, w, sig)
        fixed += product
        amp += response
        amp_residual = max(amp_residual, err)
    if not np.isfinite(amp_residual) or amp_residual > max(1.e-7, 20*st.tol):
        raise RuntimeError(f'unconverged MP2 response (max residual {amp_residual:.3g})')
    total = alpha-fixed-amp
    if not np.isfinite(total).all():
        raise RuntimeError('nonfinite polarizability')
    return dict(polarizability=total, scf_polarizability=alpha,
                corr_polarizability=-fixed-amp, fixed_amplitude=-fixed,
                amplitude_response=-amp, orbital_residual=residual,
                amplitude_residual=amp_residual, isotropic=np.trace(total)/3, **extra)


def polarizability(mf, freq=0., *, c_os=None, c_ss=None, frozen=None, auxbasis=None,
                   tol=1.e-10, max_cycle=80):
    """Electronic dipole polarizability of an RHF/UHF-based DF-MP2 state.

    Accepts the same MP2 inputs as mp2_polar.polarizability. freq may be a
    real or purely imaginary scalar or a list (hartree). A list introduces a
    leading frequency axis on response tensors. The ground-state quantities
    are shared. Both resonant and antiresonant components are retained.
    Scalar molecular ECPs give a length-gauge valence response.

    Use off-resonance frequencies. The undamped response has TDHF poles
    (also second order) and zeroth-order doubles poles. A frozen-active
    boundary introduces additional denominators. See docs/M3_MP2_DYNAMIC.md.
    """
    freqs, scalar = _frequencies(freq)
    options = dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=auxbasis)
    st = static._setup(mf, options, 3, tol, max_cycle, electric_dipole=True)
    if st.kind != 'HF' or hasattr(st.mf, 'xc'):
        raise NotImplementedError('dynamic MP2 requires an HF reference')
    return _calculate(st, freqs, scalar)


def _calculate(st, freqs, scalar, *, response_ref=None):
    """Common moving-orbital and doubles equations for HF and generalized KS."""
    st.response_ref = st.mf if response_ref is None else response_ref
    st.nfreq = len({(abs(freq), bool(freq.imag)) for freq in freqs})
    _check_gaps(st, freqs)
    mf, mol, xp = st.mf, st.mol, st.xp
    with mol.with_common_orig((0, 0, 0)):
        r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    fit = static._Fitted(mol, st.auxbasis, xp)
    relaxed = static._relax(st, fit, z_solver=_dense_z if _explicit(st) else None)
    g = st.potential(relaxed.dm)
    cache, rows = {}, []
    for freq in freqs:
        key = (abs(freq), bool(freq.imag))
        if key not in cache:
            cache[key] = _response(st, fit, relaxed, g, r, freq)
        rows.append(cache[key])
    out = rows[0] if scalar else {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    dm_ao = [c @ d @ c.T for c, d in zip(st.mo, relaxed.dm)]
    ref = xp.asarray(mf.make_rdm1())
    ref = ref if st.restricted else ref.sum(axis=0)
    dipole = mol.atom_charges() @ mol.atom_coords() - host(xp.einsum('xij,ij->x', r, ref))
    corr = -host(xp.einsum('xij,ij->x', r, sum(dm_ao)))
    out.update(frequency=freqs[0] if scalar else np.array(freqs),
               dipole=dipole+corr, scf_dipole=dipole, corr_dipole=corr,
               e_corr=relaxed.e_corr, e_tot=float(mf.e_tot)+relaxed.e_corr,
               corr_dm=host(dm_ao[0]) if st.restricted else host(dm_ao),
               residual=max(relaxed.residual, float(np.max(out['orbital_residual'])),
                            float(np.max(out['amplitude_residual']))),
               backend='cpu' if xp is np else 'gpu')
    return out

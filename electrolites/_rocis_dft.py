"""High-spin DFT/ROCIS in the orthonormal ROCIS basis."""
from numbers import Real

import numpy as np

from ._population import array_module

DEFAULT = (.18, .20, .40)


def parameters(mf, values):
    if isinstance(values, str) and values == 'default':
        values = DEFAULT
    if (not isinstance(values, (tuple, list, np.ndarray)) or np.shape(values) != (3,) or
            any(not isinstance(x, Real) or isinstance(x, bool) or not 0 <= x <= 1 for x in values)):
        raise ValueError("dftcis requires 'default' or three real coefficients in [0, 1]")
    omega, _, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if (omega != 0 or getattr(mf, 'omega', None) or mf.do_nlc()
            or not np.isfinite(hybrid) or not 0 <= hybrid <= 1):
        raise NotImplementedError('DFT/ROCIS requires a semilocal or global hybrid reference')
    return tuple(map(float, values)), float(hybrid)


def hf_focks(mf, c, spin):
    """Unscaled Slater-Condon couplings on the KS orbitals, without another SCF."""
    dm = (c[None]*spin[:, None]) @ c.T
    j, k = mf.get_jk(mf.mol, dm, hermi=1)
    return c.T @ (mf.get_hcore()+j[0]+j[1]-k) @ c


def _recoupled(h, bare, spec, labels, dets, transform, mo, closed, opened, hf, exchange, eri):
    """Transform the complete block of recouplings for each i -> a pair."""
    xp = array_module(h)
    c1, c2, c3 = spec['dftcis']
    s = spec['spin']
    n = len(mo)
    cols = np.array([r for r, label in enumerate(labels) if label[0] == 'isa']).reshape(-1, s)
    if not len(cols):
        return
    pairs = [(mo[labels[r][1]], mo[labels[r][2]]) for r in cols[:, 0]]
    # Pick the determinant with a beta particle and an alpha hole-shell
    # electron. Its row in the recoupled basis determines the metric of
    # the nonorthogonal open-shell spin flips. Its phase cancels.
    pos = {mask: r for r, mask in enumerate(dets)}
    rows = [pos[dets[0] ^ (1 << (i+n)) ^ (1 << (a+n))] for i, a in pairs]
    idx = xp.asarray(cols)
    v = transform[xp.asarray(rows)[:, None], idx]
    identity = xp.eye(s)
    metric = 1.5*identity-3*v[:, :, None]*v[:, None, :]
    i, a = xp.asarray(pairs).T
    block = idx[:, :, None], idx[:, None, :]
    direct = eri(i, i, a, a)
    # Isolate the exchange part of the spin-adapted HF block. Keeping it
    # whole makes the scaling independent of the QR basis in this space.
    base = hf[a]-hf[i]-direct
    k = bare[block]-base[:, None, None]*identity
    orbital = closed[a]-closed[i]-c1*direct
    shift = ((5./3-2*spec['hybrid'])*exchange[i]+(2./3)*(opened[a]-closed[a])
             + (c2/3)*(exchange[i]+exchange[a]))
    h[block] = orbital[:, None, None]*identity+c2*k+shift[:, None, None]*metric
    coupling = (metric @ bare[0, idx][:, :, None])[:, :, 0]
    h[0, idx] = h[idx, 0] = (2./3)*c3*coupling


def lower_factors(s, exchange='published'):
    """Weights for a virtual particle in the contracted S-1 diagonal.

    The last one scales c2. HF requires 2/s. The published value has the
    opposite sign for one coupling of the spin components.
    """
    b = (s-1)/(s+1)
    d = 1/(s*(s+1))
    return b, d, b+2*d, 2/s if exchange == 'hf' else 2*d*(s-3+4/s)


def hybrid_weight(s, hybrid, c2):
    """Open-shell exchange of the virtual in an S-1 flip from an open donor."""
    return hybrid*(s-1)/s+c2*(2*s-1)/(s*(s-1))


def _lower(spec, kind, i, a, closed, opened, exchange, eri):
    """One spin-projected flip per donor and acceptor (see M3_ROCIS_LOWER)."""
    s = spec['spin']+2
    c1, c2, _ = spec['dftcis']
    x = spec['hybrid']
    direct = eri(i, i, a, a)
    if kind == 'is':
        spectators = (exchange[a]-eri(a, a, a, a))/(s*(s-1))
        return (opened[a]-closed[i]+x*(exchange[a]-.5*exchange[i])
                + (s-1)/s*exchange[i]-c1*direct+(c2-c1)*spectators
                + c2*((1/s+1/(s-1))*exchange[i]-eri(i, a, i, a)/(s-1)))
    if kind == 'sa':
        weight = hybrid_weight(s, x, c2)
        return (opened[a]-opened[i]-c1*direct+weight*exchange[a]
                - c2*eri(i, a, i, a)/(s-1))
    b, d, w, g = lower_factors(s, spec['lower_exchange'])
    return (closed[a]-closed[i]+w*(opened[a]-closed[a])
            + b*(x*exchange[a]+closed[i]-opened[i])-d*exchange[i]
            - c1*direct+c2*g*(exchange[i]+exchange[a]))


def scale(bare, spec, labels, dets, transform, f, eri):
    """Apply the three coefficients after spin adaptation, before diagonalization."""
    xp = array_module(f)
    c1, c2, c3 = spec['dftcis']
    hybrid = spec['hybrid']
    opened = spec['ks_diagonal'][0]
    closed = spec['ks_diagonal'].mean(axis=0)
    hf = f.mean(axis=0).diagonal()
    exchange = (f[1]-f[0]).diagonal()
    mo = {int(p): j for j, p in enumerate(spec['active'])}
    h = c3*bare
    # A ROKS determinant is stationary for the KS rotations. The HF
    # orbital gradient on this determinant must not couple scalar singles.
    if not spec['change']:
        h[0, 0] = 0.
    for kind in ('is', 'sa', 'ia', 'ista'):
        rows = [r for r, label in enumerate(labels) if label[0] == kind]
        if not rows:
            continue
        idx = xp.asarray(rows)
        orbitals = xp.asarray([[mo[p] for p in labels[r][1:]] for r in rows]).T
        i, a = orbitals[0], orbitals[-1]
        if not spec['change'] and kind != 'ista':
            h[0, idx] = h[idx, 0] = 0.
        if spec['change'] == -1:
            diag = _lower(spec, kind, i, a, closed, opened, exchange, eri)
        elif spec['change']:
            diag = opened[a]-closed[i]-.5*hybrid*exchange[i]-c1*eri(i, i, a, a)
        elif kind == 'ia':
            diag = closed[a]-closed[i]-c1*eri(i, i, a, a)+2*c2*eri(i, a, i, a)
        elif kind == 'sa':
            diag = opened[a]-opened[i]-c1*eri(i, i, a, a)+c2*eri(i, a, i, a)
        else:
            t = orbitals[1]
            diag = (opened[t]-closed[i]+hybrid*(exchange[t]-.5*exchange[i])
                    - c1*eri(i, i, t, t)+c2*eri(i, t, i, t))
            if kind == 'ista':
                u = orbitals[2]
                diag += (opened[a]-opened[u]+c2*eri(u, a, u, a)
                         + c1*(eri(i, i, u, u)+eri(t, t, a, a)-eri(i, i, a, a)
                               - eri(t, t, u, u)-eri(u, u, a, a)))
        h[idx, idx] = diag
    if not spec['change']:
        _recoupled(h, bare, spec, labels, dets, transform, mo, closed, opened, hf, exchange, eri)
    return h

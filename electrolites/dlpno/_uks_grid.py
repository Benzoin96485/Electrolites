"""Moving atomic quadrature in the directional UKS orbital equations."""
from itertools import combinations_with_replacement

import numpy as np
from pyscf.dft import gen_grid, radi

from .. import _td_grid, _tda_grid
from ._second import Jet, Numpy
from ._second_integrals import _atoms


def _ao(mf, kind, center, coords, velocity):
    """Value and two derivatives of the AO and, when needed, its gradient."""
    order = int(kind != 'LDA')
    x = _td_grid._ao(mf, coords, 2+order, np)
    labels = list(_tda_grid._INDEX)[:1+3*order]
    shift = velocity[center]-velocity[_atoms(mf.mol)]

    def component(*axes):
        return x[[_tda_grid._INDEX[tuple(sorted(t+axes))] for t in labels]]

    b = sum(component(i)*shift[:, i] for i in range(3))
    c = sum(component(i, j)*(shift[:, i]*shift[:, j])*(1 if i == j else 2)
            for i, j in combinations_with_replacement(range(3), 2))
    return x[:len(labels)], b, c


def _density(a, b, c, d, kind, d1):
    """Rho, grad rho and tau. Leave out the as yet unknown second density."""
    value = _td_grid._density(a, d, kind, np)
    first, second = _tda_grid._density1(a, np.stack((b, c)), d, kind)
    second += 2*_td_grid._density(b, d, kind, np)
    if d1 is not None:
        first += _td_grid._density(a, d1, kind, np)
        second += 2*_tda_grid._density1(a, b[None], d1, kind)[0]
    return value, first, second


class Grid:
    """First pass at fixed D, second pass along D + t D' after solving CPKS."""

    def __init__(self, mf, kind, size=512):
        g = mf.grids
        adjust = (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)
        if g.becke_scheme != gen_grid.original_becke or g.radii_adjust not in adjust:
            raise NotImplementedError('UKS nuclear response requires original Becke partition weights')
        if getattr(g, 'atm_idx', None) is None or getattr(g, 'quadrature_weights', None) is None:
            raise ValueError('UKS nuclear response requires the SCF atomic quadrature metadata')
        self.mf, self.kind = mf, kind
        self.dm = np.asarray(mf.make_rdm1())
        self.size = size

    def along(self, direction, dm1=None):
        """Return explicit Exc derivatives and first Vxc, or the full Vxc curvature source."""
        mf, kind = self.mf, self.kind
        second = dm1 is not None
        out = np.zeros_like(self.dm)
        e1 = e2 = 0.
        r = direction.ravel()
        for atom, coords, w, dw, d2w in _tda_grid._blocks(mf, self.size):
            a, b, c = _ao(mf, kind, atom, coords, direction)
            weights = Jet(w, r @ dw, np.einsum('i,j,ijg->g', r, r, d2w))
            rho, p, q = np.stack([_density(a, b, c, d, kind, None if not second else dm1[s])
                                  for s, d in enumerate(self.dm)]).transpose(1, 0, 2, 3)
            raw = rho[:, 0] if kind == 'LDA' else rho
            ex, v, f, k = mf._numint.eval_xc_eff(
                mf.xc, raw, deriv=3 if second else 2, xctype=kind, spin=1)[:4]
            n = len(w)
            v, p, q = (x.reshape(-1, n) for x in (v, p, q))
            f = f.reshape(len(p), len(p), n)
            fp = np.einsum('ijg,jg->ig', f, p)
            total = rho[:, 0].sum(axis=0)
            if second:
                k = k.reshape((len(p),)*3+(n,))
                k = np.where(np.isfinite(k) | (total > 1.e-12), k, 0.)
                second_v = (np.einsum('ijg,jg->ig', f, q)
                            + np.einsum('ijkg,jg,kg->ig', k, p, p, optimize=True))
                factor = weights*Jet(v, fp, second_v)
                field = Jet(a, b, c)
                for s, u in enumerate(factor.reshape(rho.shape)):
                    out[s] += _td_grid._matrix(field, u, Numpy(np)).h
            else:
                ed = Jet(ex.reshape(-1)*total, (v*p).sum(axis=0), (fp*p+v*q).sum(axis=0))
                energy = (weights*ed).sum()
                e1 += float(energy.d)
                e2 += float(energy.h)
                u = weights*Jet(v, fp)
                for s, z in enumerate(u.reshape(rho.shape)):
                    _, first = _tda_grid._potential(a, b[None], z.v, z.d[None])
                    out[s] += first[0]
        if not np.isfinite(out).all() or not np.isfinite([e1, e2]).all():
            raise RuntimeError('nonfinite moving-grid UKS curvature')
        return out if second else (out, e1, e2)

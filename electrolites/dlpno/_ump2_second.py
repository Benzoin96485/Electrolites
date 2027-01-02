"""Implicit second derivatives of the unrestricted local MP2 pair equations."""
from functools import partial
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .._hf1e import core_only, stationary_fock
from ..dlpno_ump2 import LABELS
from ._second import Jet, einsum
from ._second_mp2 import _canonicalize, _pair_solve, _retained_space
from .response import _host


def _device(xp, a):
    if isinstance(a, Jet):
        return Jet(xp.asarray(a.v), xp.asarray(a.d), xp.asarray(a.h))
    return xp.asarray(a)


def _natural(t, n, xp, sensitivity, key):
    density = t @ t.T
    w, u = xp.linalg.eigh(density.v)
    z = _retained_space(density, w[::-1], u[:, ::-1], n)
    if n < len(w):
        sensitivity.append((key, w[-n]-w[-n-1], xp.linalg.norm(z.d)))
    return z


def _transport(p, s, chol, xp):
    """Parallel frame spanning fixed, independent PAO columns.

    Orthonormalize in the AO metric by QR rather than diagonalizing a
    squared condition number. Drop large rotations *within* that frame
    before differentiating the Fock and fitted integrals.
    """
    q, r = xp.linalg.qr(chol.T @ p.v)
    if float(xp.min(abs(xp.diag(r)))) < 1.e-10:
        raise ValueError('selected PAO columns lost rank')
    z = xp.linalg.solve(chol.T, q)
    x = xp.linalg.solve(r, xp.eye(len(r)))
    m = s.v if isinstance(s, Jet) else s
    zs = z.T @ m

    def project(y):
        return y-z @ (zs @ y)

    raw = p.d @ x
    c = -(zs @ raw)
    if isinstance(s, Jet):
        c -= .5*z.T @ s.d @ z
    dz = raw+z @ c
    # Z(t) = P(t) X (I+t C+t^2 D/2). Orthogonality fixes the
    # symmetric part of Z.T S Z'', the skew part is a gauge choice.
    zz = dz.T @ m @ dz
    if isinstance(s, Jet):
        cross = dz.T @ s.d @ z
        zz += cross+cross.T+.5*z.T @ s.h @ z
    d2z = project(p.h @ x + 2*raw @ c)-z @ zz
    return Jet(z, dz, d2z)


class Local:
    """Rebuild projected operators on the selected columns and ranks."""

    def __init__(self, base, xp, mo, overlap, r, three, metric=None):
        self.base, self.sel, self.xp = base, base.selection, xp
        self.metric, self.inverse = metric, {}
        self.s, self.r = s, r = _device(xp, overlap), _device(xp, r)
        self.chol = xp.linalg.cholesky(s.v if isinstance(s, Jet) else s)
        self.space, self.orb, self.dipoles = {}, [], {}
        if base.pair:
            three = _device(xp, three)
        for x, o in zip(mo, base.orb):
            c, lmo, f = [_device(xp, a) for a in (x.c, x.l, x.f)]
            mask = xp.asarray(o.mask)
            raw = xp.eye(len(s))-c @ (c.T @ s)
            norm = einsum('mi,mi->i', raw, s @ raw)
            p = raw * (mask/((norm + ~mask)**.5))
            # (i, auxiliary, AO). The original half transform is shared
            # over all pair domains of a spin.
            q = None
            if base.pair and o.n:
                q = (lmo.T @ three).transpose(1, 0, 2)
            self.orb.append(SimpleNamespace(l=lmo, p=p, q=q, f=lmo.T @ f @ lmo, fv=f,
                                            center=einsum('mi,xmn,ni->ix', lmo, r, lmo)))
        self.sensitivity = []
        self.pairs = [self.project(p) for p in range(len(base.pair))]
        self.links = []
        for row, pair in zip(base.links, self.pairs):
            links = []
            for q, sign, _, spin, i, k in row:
                neighbor = self.pairs[q]
                sl = pair.l.T @ s @ neighbor.l
                sr = sl if pair.same else pair.r.T @ s @ neighbor.r
                f = self.orb[spin].f
                links.append((q, .5*sign*(f[i, k]+f[k, i]), sl, sr))
            self.links.append(links)

    def canonical(self, spin, cols):
        key = spin, cols.tobytes()
        if key not in self.space:
            o = self.orb[spin]
            p = o.p[:, cols]
            z = _transport(p, self.s, self.chol, self.xp)
            u, e = _canonicalize(z, o.fv)
            self.space[key] = e, z @ u
        return self.space[key]

    def dipole(self, spin, i):
        key = spin, i
        if key not in self.dipoles:
            e, p = self.canonical(spin, self.sel.columns.dipole[key])
            x = self.orb[spin]
            d = einsum('m,xmn,na->xa', x.l[:, i], self.r, p)
            self.dipoles[key] = d, e, x.f[i, i], x.center[i]
        return self.dipoles[key]

    def distant(self, s, t, i, j):
        di, ei, fi, li = self.dipole(s, i)
        dj, ej, fj, lj = self.dipole(t, j)
        r = li-lj
        d2 = (r*r).sum()
        v = di.T @ dj-3*((r @ di)[:, None]*(r @ dj)[None, :])/d2
        return (v*_pair_solve(v, fi+fj, ei, ej)).sum()/d2**3

    def project(self, p):
        sel, xp = self.sel, self.xp
        s, t, i, j = sel.pairs[p]
        a, b = self.orb[s], self.orb[t]
        dl, dr, aux = sel.columns.dl[p], sel.columns.dr[p], sel.aux[p]
        el, pl = self.canonical(s, dl)
        er, pr = self.canonical(t, dr)
        factor = xp.asarray(self.base.fit_factor(aux))
        bl = factor @ (a.q[i][aux] @ pl)
        br = factor @ (b.q[j][aux] @ pr)
        if self.metric is not None:
            key = aux.tobytes()
            if key not in self.inverse:
                # In the fixed Cholesky frame the expansion-point metric
                # is I. The inverse then has derivatives -M' and 2M'^2-M''.
                m = _device(xp, self.metric[np.ix_(aux, aux)])
                m1, m2 = (factor @ x @ factor.T for x in (m.d, m.h))
                self.inverse[key] = Jet(xp.eye(len(aux)), -m1, 2*m1 @ m1-m2)
            br = self.inverse[key] @ br
        k = bl.T @ br
        if s == t:
            k = k-k.T
        shift = a.f[i, i]+b.f[j, j]
        amp = _pair_solve(k, shift, el, er)
        ranks = sel.ranks[p]
        ul = _natural(amp, ranks[0], xp, self.sensitivity, (p, 0))
        ur = ul if s == t else _natural(amp.T, ranks[1], xp, self.sensitivity, (p, 1))
        vl, el = _canonicalize(pl @ ul, a.fv)
        vr, er = (vl, el) if s == t else _canonicalize(pr @ ur, b.fv)
        ul, ur = ul @ vl, ur @ vr
        kp = ul.T @ k @ ur
        trunc = (k*amp).sum()-(kp*(ul.T @ amp @ ur)).sum()
        return SimpleNamespace(k=kp, shift=shift, same=s == t, l=pl @ ul, r=pr @ ur,
                               gap=el.v[:, None]+er.v[None, :]-shift.v,
                               fl=el.frame, fr=er.frame, trunc=trunc)

    def amplitudes(self, info):
        """Reuse the value Jacobian for the solution and both responses.

        Occupied links are oriented. Reversing a same-spin pair changes
        its sign because only the antisymmetric amplitude is stored.
        """
        pairs, xp = self.pairs, self.xp
        if not pairs:
            return []
        bounds = np.cumsum([0]+[p.k.size for p in pairs])

        def pack(xs):
            return _host(xp.concatenate([x.ravel() for x in xs]))

        def unpack(flat):
            x = xp.asarray(flat)
            return [x[a:b].reshape(p.k.shape) for a, b, p in zip(bounds, bounds[1:], pairs)]

        gap = pack([p.gap for p in pairs])

        def apply(flat):
            ts = unpack(flat)
            y = [p.gap*t for p, t in zip(pairs, ts)]
            for a, row in zip(y, self.links):
                for q, f, left, right in row:
                    a -= f.v*(left.v @ ts[q] @ right.v.T)
            return pack(y)

        op = LinearOperator((len(gap), len(gap)), matvec=apply, dtype=float)
        pre = LinearOperator(op.shape, matvec=lambda x: x/gap, dtype=float)

        def solve(z, key):
            rhs = -pack(z)
            x, status = gmres(op, rhs, M=pre, rtol=2.e-12, atol=2.e-14, maxiter=100)
            error = float(np.max(abs(apply(x)-rhs)))
            if status or not np.isfinite(error) or error > 1.e-8:
                raise RuntimeError(f'local UMP2 {key} error {error:.3e}, status {status}')
            info[key] = error
            return unpack(x)

        ts = [Jet(t) for t in solve([p.k.v for p in pairs], 'amplitudes')]
        for order in ('d', 'h'):
            rhs = []
            for p, t, row in zip(pairs, ts, self.links):
                r = p.k+p.fl @ t+t @ p.fr-p.shift*t
                for q, f, left, right in row:
                    r = r-f*(left @ ts[q] @ right.T)
                rhs.append(getattr(r, order))
            for t, x in zip(ts, solve(rhs, 'amplitudes_'+order)):
                setattr(t, order, x)
        return ts

    def correlation(self, info, tolerance):
        terms = {(label, key): Jet(self.xp.zeros(())) for label in LABELS.values()
                 for key in ('pairs', 'pno_trunc', 'dipole')}
        for p, t, (s, u, _, _) in zip(self.pairs, self.amplitudes(info), self.sel.pairs):
            label, weight = LABELS[s, u], .5 if p.same else 1.
            terms[label, 'pairs'] = terms[label, 'pairs'] + weight*(p.k*t).sum()
            terms[label, 'pno_trunc'] = terms[label, 'pno_trunc'] + weight*p.trunc
        for s, t, i, j in self.sel.distant:
            k = LABELS[s, t], 'dipole'
            terms[k] = terms[k]+self.distant(s, t, i, j)
        d, h, error = {}, {}, {}
        for (label, term), x in terms.items():
            scale = self.base.c_os if label == 'ab' else self.base.c_ss
            name = label+'.'+term
            error[name] = abs(float(x.v)-self.base.spin_components[label][term])
            d[name], h[name] = scale*float(x.d), scale*float(x.h)
            if not np.isfinite([error[name], d[name], h[name]]).all() or error[name] > tolerance:
                raise RuntimeError(f'failed replay of {name}, energy error {error[name]:.3e}')
        if self.sensitivity:
            data = _host(self.xp.stack([self.xp.stack([gap, rate])
                                       for _, gap, rate in self.sensitivity]))
            k = int(data[:, 1].argmax())
            (p, side), _, _ = self.sensitivity[k]
            info['pno_motion'] = dict(pair=self.sel.pairs[p], side=side,
                                      gap=float(data[k, 0]), rate=float(data[k, 1]),
                                      minimum_gap=float(data[:, 0].min()))
        info['energy_errors'] = error
        return d, h


def _prepare(base, backend, energy_tolerance):
    from ._ump2_orbitals import UOrbitals

    if backend is None:
        xp = base.xp
    elif backend == 'cupy':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    if not np.isfinite(energy_tolerance) or energy_tolerance < 0:
        raise ValueError('energy_tolerance must be finite and nonnegative')
    mf = base.mf
    if (mf.mol.has_ecp_soc() or getattr(mf.mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None):
        raise NotImplementedError('analytic unrestricted Hessians require a molecular scalar reference')
    if (base.reference_on_gpu or hasattr(mf, 'xc')) and not np.allclose(
            stationary_fock(mf, dm=mf.make_rdm1()), base.fock, atol=1.e-8, rtol=0.):
        source = 'GPU' if base.reference_on_gpu else 'parent'
        raise ValueError(f'host operator does not reproduce the {source} Fock')
    if not base.e:
        base.kernel()
    return xp, UOrbitals(base)


def _workspace(base, xp):
    n, na = base.mol.nao, base.auxmol.nao
    need = 8*(3*na*n*n+3*na*n*sum(o.n for o in base.orb)+18*n*n)
    if xp is np:
        from pyscf import lib
        if need > 1.e6*(base.mf.max_memory-lib.current_memory()[0]):
            raise MemoryError(f'Dense three-centre response needs about {need/1.e6:.1f} MB')
    else:
        from .ump2_gpu import _budget, _check
        _check(need, _budget(base), 'dense three-centre response')
    return n, na


def field_hessian(base, operators, backend, energy_tolerance):
    from ..dlpno_field import FieldHessian, _real
    from ._second_driver import from_directions

    xp, u = _prepare(base, backend, energy_tolerance)
    ops = u.r if operators is None else _real(operators, 'AO potentials')
    if ops.ndim == 2:
        ops = ops[None]
    if ops.ndim == 3:
        ops = np.broadcast_to(ops[:, None], (len(ops), 2, *ops.shape[1:]))
    if (ops.ndim != 4 or not len(ops) or ops.shape[1:] != base.fock.shape
            or not np.allclose(ops, ops.swapaxes(-1, -2), atol=1.e-12, rtol=1.e-12)):
        raise ValueError('expected nonempty real symmetric AO potentials')
    # Retain a single dense AO three-centre tensor over all directions.
    three = None
    if base.pair:
        n, na = _workspace(base, xp)
        three = xp.empty((na, n, n))
        for start, stop, a, b in base._aux_blocks():
            block = base.ao_block(start, stop)
            three[a:b] = _device(xp, block if xp is base.xp else _host(block))

    def evaluate(i, j, info):
        v = ops[i] if i == j else ops[i]+ops[j]
        mo, ref = u.field(v, info)
        local = Local(base, xp, mo, u.s, u.r, three)
        d, h = local.correlation(info, energy_tolerance)
        d['reference'], h['reference'] = ref
        return d, h

    return FieldHessian(*from_directions(len(ops), evaluate))


def nuclear_hessian(base, directions, fields, backend, energy_tolerance):
    from pyscf import scf
    from ..dlpno_field import FieldHessian
    from ._second_driver import from_directions
    from ._second_integrals import Interactions, OneElectron

    mf = base.mf
    if not np.allclose(mf.get_hcore(), scf.hf.get_hcore(base.mol), atol=1.e-10, rtol=1.e-12):
        raise NotImplementedError('nuclear curvature needs the bare molecular core Hamiltonian')
    xp, u = _prepare(base, backend, energy_tolerance)
    if base.pair:
        _workspace(base, xp)
    ao = OneElectron(mf)
    jk = None if core_only(mf) else Interactions(mf, base.auxmol)
    grid = None
    if u.xc_kind is not None:
        from ._uks_grid import Grid
        grid = Grid(mf, u.xc_kind)
    dm = np.asarray(mf.make_rdm1())
    charges, coords = base.mol.atom_charges(), base.mol.atom_coords()

    def evaluate(i, j, info):
        v = directions[i] if i == j else directions[i]+directions[j]
        field = fields[i] if i == j else fields[i]+fields[j]
        overlap, position, (dh, d2h), (dn, d2n) = ao.along(v)
        dh += np.einsum('x,xij->ij', field, u.r)
        d2h += 2*np.einsum('x,xij->ij', field, position[0])
        dn -= charges @ coords @ field
        d2n -= 2*charges @ v @ field
        mo, ref = u.respond(dh, info, overlap, position, d2h=d2h,
                            jk=None if jk is None else jk.potential(v, dm), nuclear=(dn, d2n),
                            grid=partial(grid.along, v) if grid and v.any() else None)
        three = m = None
        if base.pair:
            b, m = jk.correlation.along(v)
            three = b.transpose(2, 0, 1)
        local = Local(base, xp, mo, Jet(u.s, *overlap), Jet(u.r, *position), three, m)
        d, h = local.correlation(info, energy_tolerance)
        d['reference'], h['reference'] = ref
        return d, h

    return FieldHessian(*from_directions(len(directions), evaluate))

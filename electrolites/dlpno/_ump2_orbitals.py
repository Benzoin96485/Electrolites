"""First and second derivatives of a real spin-localized UHF or UKS reference."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .._hf1e import core_only
from ._second import Jet
from ._second_orbitals import _boys_second
from .orbital_response import boys_response
from .reference_cpu import boys_curvature


def _max(x):
    return float(np.max(np.abs(x), initial=0.))


def _density(c, dc):
    return np.asarray([d @ x.T + x @ d.T for x, d in zip(c, dc)])


def _blocks(base, spin):
    """Separate the frozen, independently localized core and valence subspaces."""
    nc, n = base.ncore, base.nocc[spin]
    group = np.zeros(n, int)
    active = []
    for index, (a, b) in enumerate(base._blocks(spin), start=1):
        group[a:b] = index
        if b > a:
            active.append((slice(a, b), slice(a-nc, b-nc)))
    return group[:, None] != group, active


class UOrbitals:
    def __init__(self, base, *, frozen=None):
        self.canonical = frozen is not None
        self.base, self.mf = base, base.mf
        self.xc_kind, self.response = None, None
        if hasattr(self.mf, 'xc'):
            ni, xc = self.mf._numint, self.mf.xc
            kind = ni._xc_type(xc)
            if kind != 'HF':
                if (self.mf.do_nlc() or kind not in ('LDA', 'GGA', 'MGGA')
                        or ni.libxc.needs_laplacian(xc)):
                    raise NotImplementedError('UKS response requires LDA, GGA or a tau functional')
                ni.libxc.test_deriv_order(xc, 3, raise_error=True)
                self.xc_kind = kind
            self.response = self.mf.gen_response(self.mf.mo_coeff, self.mf.mo_occ, hermi=1)
        self.s, self.f = base.s, base.fock
        self.co, self.cv, self.e, self.gaps = [], [], [], []
        self.split, self.active, self.boys = [], [], []
        for s, n in enumerate(base.nocc):
            c, e = self.mf.mo_coeff[s], self.mf.mo_energy[s]
            if _max(c.T @ self.f[s] @ c - np.diag(e)) > 1.e-7:
                raise ValueError('canonical UHF or UKS orbitals required, use tighten on the reference')
            if self.canonical:
                mask, blocks = frozen[s][:, None] != frozen[s], ()
            else:
                mask, blocks = _blocks(base, s)
            gap = e[n:, None] - e[:n]
            if np.any(gap < 1.e-8):
                raise ValueError('occupied and virtual spin spaces must be separated')
            if np.any(abs(e[:n, None]-e[:n])[mask] < 1.e-8):
                raise ValueError('a core boundary splits degenerate occupied spin orbitals')
            self.split.append(mask)
            self.active.append(blocks)
            self.boys.append([boys_curvature(base.mol, base.orb[s].l[:, ix])[0]
                              for _, ix in blocks])
            self.co.append(c[:, :n])
            self.cv.append(c[:, n:])
            self.e.append(e[:n])
            self.gaps.append(gap)
        with base.mol.with_common_orig((0., 0., 0.)):
            self.r = base.mol.intor_symmetric('int1e_r', comp=3)
        self.offsets = np.cumsum([0]+[g.size for g in self.gaps])

    def potential(self, dm):
        if core_only(self.mf):
            return np.zeros_like(dm)
        if self.response is not None:
            return np.asarray(self.response(dm))
        return np.asarray(self.mf.get_veff(self.base.mol, dm))

    def solve(self, overlaps, fock):
        """UCPHF. Resolve occupied rotations only between distinct subspaces.

        For a second response each spin has its own effective metric and
        the effective source need not be symmetric.
        """
        co, cv = self.co, self.cv
        u0 = [-.5*c.T @ ds @ c for c, ds in zip(co, overlaps)]
        fixed = [c @ u for c, u in zip(co, u0)]
        sources = [f @ c - ds @ c*e for c, ds, f, e in zip(co, overlaps, fock, self.e)]

        def project(z):
            return np.concatenate([(v.T @ x).ravel() for v, x in zip(cv, z)])

        def expand(flat):
            return [v @ flat[a:b].reshape(g.shape) for v, g, a, b in
                    zip(cv, self.gaps, self.offsets, self.offsets[1:])]

        def induced(dc):
            return [f @ c for f, c in zip(self.potential(_density(co, dc)), co)]

        gap = np.concatenate([g.ravel() for g in self.gaps])
        x, error = np.zeros_like(gap), 0.
        if len(gap):
            def apply(y):
                return gap*y + project(induced(expand(y)))

            rhs = -project(sources)-project(induced(fixed))
            op = LinearOperator((len(x), len(x)), matvec=apply, dtype=float)
            pre = LinearOperator(op.shape, matvec=lambda y: y/gap, dtype=float)
            x, status = gmres(op, rhs, M=pre, rtol=2.e-12, atol=2.e-14, maxiter=100)
            error = _max(apply(x)-rhs)
            if status or not np.isfinite(error) or error > 1.e-8:
                raise RuntimeError(f'UCPHF error {error:.3e}, status {status}')
        dc = [a+b for a, b in zip(fixed, expand(x))]
        df = self.potential(_density(co, dc))
        de, metric = [], 0.
        for s, (c, e, mask) in enumerate(zip(co, self.e, self.split)):
            # F C = S C E, with a full E in each transported block.
            b = c.T @ (sources[s]+df[s] @ c)
            diff = e[None, :]-e[:, None]
            u = u0[s].copy()
            u[mask] = b[mask]/diff[mask]
            dc[s] += c @ (u-u0[s])
            de.append(b-diff*u)
            metric = max(metric, _max(u+u.T-2*u0[s]))
        if metric > 1.e-7:
            raise RuntimeError(f'the occupied metric changed by {metric:.3e}')
        return dc, fock+df, de, dict(residual=error, metric=metric)

    def field(self, v, info):
        ds = np.zeros_like(self.s)
        dr = np.zeros_like(self.r)
        return self.respond(v, info, (ds, ds), (dr, dr))

    def respond(self, dh, info, overlap, position, *, d2h=0., jk=None, nuclear=(0., 0.),
                grid=None):
        """Solve moving-metric spin equations and differentiate the SCF energy derivative."""
        ds, d2s = overlap
        dr, d2r = position
        dm = np.asarray(self.mf.make_rdm1())
        if jk is None or core_only(self.mf):
            g1, g2, linear = np.zeros_like(dm), 0., lambda _: 0.
        else:
            g1, g2, linear = jk
        if grid is None:
            xc1 = e1 = e2 = 0.
        else:
            xc1, e1, e2 = grid()
        dc, df, de, info['ucphf'] = self.solve((ds, ds), dh+g1+xc1)
        dm1 = _density(self.co, dc)
        nonlinear = np.asarray([2*d @ d.T for d in dc])
        source = d2h + g2 + 2*linear(dm1) + self.potential(nonlinear)
        if grid is not None:
            # Includes the moving AO basis, partition and the explicit
            # quadratic XC term at D+tD'. The unknown D'' enters in solve.
            xc2 = grid(dm1)
            info['xc'] = dict(kind=self.xc_kind, moving=True, xc_source_max=_max(xc2))
            source += xc2
        elif self.xc_kind is not None:
            # The first response acts on D''. The third XC derivative
            # contributes the independent quadratic source Kxc[D',D'].
            from .._td_grid import unrestricted_kxc
            k = unrestricted_kxc(self.mf, self.xc_kind, dm, dm1, np, 2048, finite_tail=True)
            if not np.isfinite(k).all():
                raise RuntimeError('Nonfinite UKS XC curvature')
            info['xc'] = dict(kind=self.xc_kind, kxc_max=_max(k))
            source += k
        metric, force, w, w1 = [], [], [], []
        for s, (c, d, e) in enumerate(zip(self.co, dc, self.e)):
            sc = self.s @ c
            a = d.T @ ds @ c
            extra = 2*sc @ (d.T @ self.s @ d+a+a.T) @ sc.T
            b = 2*(df[s] @ d-ds @ d*e-(self.s @ d+ds @ c) @ de[s]) + extra @ c*e
            metric.append(d2s+extra)
            force.append(b @ sc.T)
            w.append((c*e) @ c.T)
            z = (d*e) @ c.T
            w1.append(z+z.T+c @ de[s] @ c.T)
        d2c, total, _, info['ucphf_second'] = self.solve(metric, source+force)
        d2f = total-force
        orbitals = [None, None] if self.canonical else self.localize(dc, d2c, dr, d2r, info)
        energy1 = nuclear[0]+e1+np.sum(dm*(dh+.5*g1)-np.asarray(w)*ds)
        energy2 = nuclear[1]+e2+np.sum(dm1*(dh+g1+xc1)+dm*(d2h+.5*g2)
                                    -np.asarray(w1)*ds-np.asarray(w)*d2s)
        return [SimpleNamespace(l=lmo, c=Jet(c, d, h), f=Jet(f, g, j))
                for lmo, c, d, h, f, g, j in zip(orbitals, self.co, dc, d2c, self.f, df, d2f)], (
            float(energy1), float(energy2))

    def localize(self, dc, d2c, dr, d2r, info):
        base, r = self.base, self.r
        out = [Jet(o.l) for o in base.orb]
        info.update(localization=self.boys, boys=[])
        for s, blocks in enumerate(self.active):
            for canonical, active in blocks:
                lmo = base.orb[s].l[:, active]
                a = self.co[s][:, canonical].T @ self.s @ lmo
                q = dc[s][:, canonical] @ a
                dl, b1 = boys_response(base.mol, lmo, q, r, dr)
                k = lmo.T @ self.s @ (dl-q)
                q2 = d2c[s][:, canonical] @ a + 2*q @ k + lmo @ k @ k
                d2l, b2 = _boys_second(base.mol, lmo, dl, q2, r, dr, d2r)
                if b1['nullity'] or b2['nullity']:
                    raise ValueError('singular spin localization Hessian')
                info['boys'].append((s, b1, b2))
                out[s][:, active] = Jet(lmo, dl, d2l)
        return out

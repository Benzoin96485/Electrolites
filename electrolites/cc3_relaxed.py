"""Static CC3 and CCSD polarizability and dipole with relaxed orbitals.

    from electrolites.cc3_relaxed import polarizability
    a = polarizability(mf, 'cc3', frozen=1)    # RHF or UHF, CPU or GPU
    print(a['alpha'], a['dipole'])

These are analytic derivatives of the energy of an SCF and CC calculation
carried out in a static electric field. The coupled-perturbed Hartree-Fock
equations give the orbitals to second order, and the residual programs of
cc3_response give everything else. Equations, limits and checks:
docs/M3_CC3_RELAXED.md.
"""
import numpy as np

from . import cc_triples as ct
from ._cc_gradient import _response
from ._nuclear_response import _coupled
from ._polar_response import _orbitals
from ._population import array_module, host
from .cc3_response import CC3

__all__ = ['polarizability', 'dipole', 'Orbitals']

_PAIRS = [(i, j) for i in range(3) for j in range(i, 3)]


def _comm(a, k):
    return a @ k-k @ a


def _turn(b, k):
    """[B^P, K] for symmetric B^P and antisymmetric K, all orbitals."""
    xp = array_module(b)
    m = xp.tensordot(b, k, axes=(1, 0)).transpose(0, 2, 1)
    return m+m.transpose(1, 0, 2)


class Orbitals:
    """Hartree-Fock orbitals C exp(K) in a static field, to second order.

    K is antisymmetric. Its occupied-virtual block keeps the Brillouin
    condition and its frozen-active block keeps the Fock matrix free of
    frozen-active elements. Active occupied orbitals are not rotated among
    themselves, and neither are active virtual ones, so their Fock blocks
    become nondiagonal and no small denominators occur.
    """

    def __init__(self, cc, tol=1e-10, max_cycle=60):
        mf = self.mf = cc.mf
        if getattr(mf, 'with_x2c', None) is not None:
            raise ValueError('scalar-relativistic Hamiltonians are not supported')
        self.cc, self.tol, self.max_cycle = cc, tol, max_cycle
        xp = self.xp = array_module(mf.mo_coeff)
        c, e, occ = (np.asarray(host(x)) for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
        if cc.restricted:
            c, e, occ = c[None], e[None], occ[None]
        if (np.diff(occ, axis=-1) > 0).any():
            raise ValueError('occupied orbitals must precede virtual orbitals')
        fock = host(mf.get_fock()).reshape(len(c), *c.shape[1:2]*2)
        if max(abs(x.T @ f @ x-np.diag(y)).max() for x, f, y in zip(c, fock, e)) > 1e-5:
            raise ValueError('canonical orbitals are required, including the frozen ones')
        self.c, self.e = [xp.asarray(x) for x in c], [xp.asarray(np.diag(x)) for x in e]
        self.n = [xp.asarray(np.diag(1.*(x > 0))) for x in occ]
        self.nocc = [int((x > 0).sum()) for x in occ]
        self.weight = 2. if cc.restricted else 1.
        # 1/(e_p-e_q) between frozen and active orbitals of equal occupation
        self.cut = []
        for x, o, m in zip(e, occ, cc.active):
            mixed = (m[:, None] != m[None]) & ((o > 0)[:, None] == (o > 0)[None])
            gap = np.where(mixed, x[:, None]-x[None], np.inf)
            if abs(gap).min() < 1e-4:
                raise ValueError('frozen and active orbitals are degenerate')
            self.cut.append(xp.asarray(1/gap))
        self.spaces = _orbitals(mf, xp)
        self.kernel = _response(mf, xp)
        self.residual = 0.

    def _potential(self, p):
        """Fock response to MO densities p[s][n], in the MO basis."""
        d = self.xp.stack([c @ x @ c.T for c, x in zip(self.c, p)])
        g = self.kernel(2*d[0])[None] if self.cc.restricted else self.kernel(d)
        return [c.T @ self.xp.asarray(x) @ c for c, x in zip(self.c, g)]

    def _solve(self, known):
        """Occupied-virtual K from the Fock matrices ``known``."""
        xp = self.xp
        rhs = [f[:, n:, :n] for f, n in zip(known, self.nocc)]
        out = [xp.zeros_like(f) for f in known]
        if any(r.size for r in rhs):
            u, _, error = _coupled(self.mf, self.spaces, rhs, xp, self.tol, self.max_cycle,
                                   kernel=self.kernel)
            self.residual = max(self.residual, error)
            for k, x, n in zip(out, u, self.nocc):
                k[:, n:, :n], k[:, :n, n:] = x, -x.swapaxes(1, 2)
        return out

    def _finish(self, known, k, p):
        """Add the frozen-active K. Returns K and the Fock change."""
        f = []
        for x, g, kk, e, cut in zip(known, self._potential(p), k, self.e, self.cut):
            x = x+g
            kk -= x*cut
            x = x+_comm(e, kk)
            f.append(x)
        for x, cut, n in zip(f, self.cut, self.nocc):
            if x[:, n:, :n].size:
                self.residual = max(self.residual, float(abs(x[:, n:, :n]).max()))
        if self.residual > max(1e-7, 100*self.tol):
            raise RuntimeError(f'orbital response not converged ({self.residual:.2g})')
        return k, f

    def first(self, operators):
        """First order for AO operators: K, Fock change, density change."""
        x = self.xp.asarray(operators)
        self.x = [c.T @ x @ c for c in self.c]
        k = self._solve(self.x)
        self.p1 = [_comm(a, n) for a, n in zip(k, self.n)]
        # G(P) includes the occupied-virtual K only: frozen-active K keeps P.
        self.k1, self.f1 = self._finish(self.x, k, self.p1)
        # Fock change in the unperturbed basis
        self.g1 = [f-_comm(e, a) for f, e, a in zip(self.f1, self.e, self.k1)]
        return self

    def second(self, pairs=_PAIRS):
        """The mixed second order for pairs of the operators."""
        i, j = map(list, zip(*pairs))
        known, p = [], []
        for k, g, e, n in zip(self.k1, self.g1, self.e, self.n):
            a, b = k[i], k[j]
            p.append(.5*(_comm(a, _comm(b, n))+_comm(b, _comm(a, n))))
            known.append(_comm(g[i], b)+_comm(g[j], a)
                         + .5*(_comm(_comm(e, a), b)+_comm(_comm(e, b), a)))
        full = [x+g for x, g in zip(known, self._potential(p))]
        k = self._solve(full)
        p = [x+_comm(a, n) for x, a, n in zip(p, k, self.n)]
        self.k2, self.f2 = self._finish(known, k, p)
        return self

    def polarizability(self):
        """Coupled-perturbed Hartree-Fock polarizability."""
        return -self.weight*host(sum(self.xp.einsum('xpq,ypq->xy', x, p)
                                     for x, p in zip(self.x, self.p1)))


class _Changes:
    """Changes of the active Fock blocks and factors, in spin orbitals."""

    def __init__(self, cc, orbitals):
        self.cc, self.orb, xp = cc, orbitals, cc.xp
        nmo, naux = max(len(e) for e in orbitals.e), cc.factors.B[0].shape[2]
        v, o = cc.eq.nv, cc.eq.no
        pairs = o*v**3+o*o*v*v+o**3*v
        need = 8.*(len(cc.factors.B)*6*nmo**2*naux+6*(o+v)**2*naux+5*pairs)
        cc._room(need+4*cc.triples_bytes, 'The relaxed response')
        b = ct._three_index(cc.mf, [host(c) for c in orbitals.c], cc.auxbasis, xp,
                            cc.cd_tol, cc.max_memory)
        self.act = [xp.asarray(np.flatnonzero(m)) for m in cc.active]
        # The factors are unique up to a rotation of P: it has to be the same.
        for x, a, y in zip(b, self.act, cc.factors.B):
            part = x[a][:, a]
            if part.shape != y.shape or float(abs(part-y).max()) > 1e-7:
                raise RuntimeError('the three-index factors could not be reproduced')
        self.b = [xp.ascontiguousarray(x) for x in b]
        self.k1 = [xp.asarray(self._move(k)) for k in orbitals.k1]
        self.b1 = [[_turn(x, a) for a in k] for x, k in zip(self.b, self.k1)]

    def _move(self, a):
        return host(a) if self.cc.xp is np else a

    def _embed(self, f, b):
        """Spin-orbital oo, ov, vv blocks of the active space."""
        cc, xp, eq = self.cc, self.cc.xp, self.cc.eq
        no, nv, naux = eq.no, eq.nv, b[0].shape[2]
        field = dict(oo=xp.zeros((no, no)), vv=xp.zeros((nv, nv)), ov=None, vo=None)
        new = dict(oo=xp.zeros((no, no, naux)), ov=xp.zeros((no, nv, naux)),
                   vv=xp.zeros((nv, nv, naux)))
        two = 2 if cc.restricted else 1
        for x, y, a, n, o, v in zip(f*two, b*two, self.act*two, cc.factors.nocc*two,
                                    eq.occ, eq.vir):
            x = xp.asarray(self._move(x))[a][:, a]
            y = y[a][:, a]
            field['oo'][o, o], field['vv'][v, v] = x[:n, :n], x[n:, n:]
            new['oo'][o, o], new['ov'][o, v], new['vv'][v, v] = y[:n, :n], y[:n, n:], y[n:, n:]
        return field, new

    def first(self, n):
        return self._embed([f[n] for f in self.orb.f1], [b[n] for b in self.b1])

    def second(self, pair):
        i, j = _PAIRS[pair]
        b = []
        for x, x1, k1, k2 in zip(self.b, self.b1, self.k1, self.orb.k2):
            y = .5*_turn(x1[i], k1[j])
            y += y if i == j else .5*_turn(x1[j], k1[i])
            b.append(y+_turn(x, self.cc.xp.asarray(self._move(k2[pair]))))
        return self._embed([f[pair] for f in self.orb.f2], b)


def _prepare(cc, tol, max_cycle):
    if not isinstance(cc, CC3):
        raise TypeError('a CC3 object of cc3_response is required')
    with cc.mf.mol.with_common_orig((0., 0., 0.)):
        ao = cc.mf.mol.intor('int1e_r')
    orb = Orbitals(cc, tol, max_cycle).first(ao)
    cc.solve_lambda()
    return orb, _Changes(cc, orb)


def _sources(cc, legs):
    """Derivatives of the correlation energy and residuals of three fields."""
    (l1, l2), s = cc.solve_lambda(), cc.space
    slope, rows = [], []
    for field, factors in legs:
        e, r1, r2 = cc.eq.first(0., None, field, factors=factors)
        slope.append(float(e+(l1*r1).sum()+.25*(l2*r2).sum()))
        rows.append(s.pack((r1, r2)))
    return np.array(slope), rows


def dipole(cc, *, z_tol=1e-10, max_cycle=60):
    """Dipole moment (atomic units) as the derivative of the relaxed energy."""
    _, new = _prepare(cc, z_tol, max_cycle)
    return cc.scf_dipole-_sources(cc, [new.first(n) for n in range(3)])[0]


def polarizability(mf, method='cc3', *, z_tol=1e-10, z_max_cycle=60, **kw):
    """Static polarizability -d2E/dF2 with the field in the SCF.

    mf      RHF or UHF object, or a CC3 object of cc3_response.
    method  'cc3' or 'ccsd'. Further options are those of CC3.
    z_tol   tolerance of the coupled-perturbed Hartree-Fock equations.

    Returns alpha, isotropic, scf_alpha (coupled-perturbed Hartree-Fock),
    dipole (relaxed), e_tot and the residuals of all linear equations.
    """
    if isinstance(mf, CC3):
        if kw or method not in ('cc3', mf.method):
            raise ValueError('options belong to the CC3 object')
        cc = mf
    else:
        cc = CC3(mf, method, **kw)
    orb, new = _prepare(cc, z_tol, z_max_cycle)
    orb.second()
    eq, s, left = cc.eq, cc.space, cc.solve_lambda()
    changes = [new.first(n) for n in range(3)]
    slope, rows = _sources(cc, changes)
    t, error = cc._solve(cc._right(0.), -cc.xp.stack(rows), 0.)
    legs = [eq.leg(0., s.unpack(v), f, factors=b) for v, (f, b) in zip(t, changes)]
    corr = np.zeros((3, 3))
    for i in range(3):
        pairs = [n for n, p in enumerate(_PAIRS) if p[0] == i]
        row = eq.second(left, legs[i], legs[i:], lambda n: new.second(pairs[n]))
        corr[i, i:] = corr[i:, i] = -np.real(row)
    scf = orb.polarizability()
    alpha = scf+corr
    return dict(alpha=alpha, isotropic=float(np.trace(alpha))/3, scf_alpha=scf,
                dipole=cc.scf_dipole-slope, e_tot=cc.e_tot, residual=error,
                adjoint_residual=cc.adjoint_residual, orbital_residual=orb.residual,
                amplitude_residual=cc.amplitude_residual, method=cc.method, backend=cc.backend,
                definition='static second derivative of the energy, relaxed orbitals')

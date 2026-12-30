"""Coupled orbital and signed excitation response for real UHF or UKS."""
import numpy as np
from pyscf import lib

from . import _td_resolvent, _td_response, _utd_response, excited_population, tda_hessian
from ._population import array_module, real_array


def _t(m):
    return m.swapaxes(-1, -2)


def _charge(mf, solvent, xp):
    response = mf.gen_response(hermi=1)
    batch = 16 if xp is np and getattr(mf, '_eri', None) is None else 32

    def apply(d):
        result = xp.empty_like(d)
        for i, j in lib.prange(0, d.shape[1], batch):
            block = d[:, i:j]
            result[:, i:j] = response(block)
            if solvent is not None:
                result[:, i:j] += solvent.response(block.sum(axis=0))
        return result

    return apply


class Space:
    """All spin-conserving pairs, alpha then beta, virtual index first."""

    def __init__(self, mf, c, occ, solvent):
        self.xp = xp = array_module(c)
        self.orbitals, self.shapes, self.sizes = [], [], []
        eps = real_array(xp, mf.mo_energy, 'orbital energies')
        if eps.shape != occ.shape:
            raise ValueError('expected one energy per orbital and spin')
        gaps = []
        for spin in range(2):
            io, iv = occ[spin] > 0, occ[spin] == 0
            o, v = c[spin][:, io], c[spin][:, iv]
            eo, ev = eps[spin, io], eps[spin, iv]
            gap = ev[:, None]-eo
            self.orbitals.append((o, v, eo, ev))
            self.shapes.append(gap.shape)
            self.sizes.append(gap.size)
            gaps.append(gap.ravel())
        self.gap = xp.concatenate(gaps)
        self.n = len(self.gap)
        if not self.n or not bool(xp.all(self.gap > 0)):
            raise ValueError('positive occupied-virtual gaps required for both spins')
        self.charge = _charge(mf, solvent, xp)
        self.s = mf.get_ovlp()
        self.a, self.b, orbital = self._matrices(mf, solvent)
        if not xp.allclose(orbital, orbital.T, rtol=0., atol=1.e-8):
            raise ValueError('expected symmetric orbital response')
        orbital = .5*(orbital+orbital.T)
        if xp is np:
            from scipy.linalg import lu_factor, lu_solve
        else:
            from cupyx.scipy.linalg import lu_factor, lu_solve
        lu = lu_factor(orbital)
        if not float(abs(lu[0].diagonal()).min()) > 1.e-12:
            raise ValueError('singular unrestricted orbital response')
        self.solve = lambda rhs: lu_solve(lu, -rhs.T).T

    def pack(self, blocks):
        return self.xp.concatenate([v.reshape(*v.shape[:-2], n)
                                    for v, n in zip(blocks, self.sizes, strict=True)], axis=-1)

    def split(self, flat):
        parts = self.xp.split(flat, [self.sizes[0]], axis=-1)
        return tuple(m.reshape(*flat.shape[:-1], *s) for m, s in zip(parts, self.shapes))

    def _project(self, f):
        return self.pack([v.T @ field @ o for field, (o, v, _, _) in zip(f, self.orbitals)])

    def _matrices(self, mf, solvent):
        """A, B and the orbital Hessian. Use distinct transition and static fields."""
        xp = self.xp
        response = mf.gen_response(hermi=0)
        a = xp.diag(self.gap)
        b, orbital = xp.empty_like(a), xp.empty_like(a)
        batch = 16 if xp is np and getattr(mf, '_eri', None) is None else 32
        for i, j in lib.prange(0, self.n, batch):
            x = xp.zeros((j-i, self.n))
            x[xp.arange(j-i), xp.arange(i, j)] = 1.
            p = xp.stack([v @ t @ o.T for t, (o, v, _, _) in zip(self.split(x), self.orbitals)])
            f = response(p)
            a[i:j] += self._project(f)
            b[i:j] = self._project(_t(f))
            orbital[i:j] = a[i:j]+b[i:j]
            if solvent is not None:
                total = p.sum(axis=0)
                reaction = self._project([solvent.response(total, transition=True)]*2)
                orbital[i:j] += 2*self._project([solvent.response(total)]*2)
                a[i:j] += reaction
                b[i:j] += reaction
        return a, b, orbital

    def differentiate(self, s1, f1):
        """CP-UHF in parallel occupied and virtual frames for every perturbation."""
        xp = self.xp
        base, occupied = [], []
        for o, v, eo, ev in self.orbitals:
            oo, vo, vv = (o.T @ s1 @ o, v.T @ s1 @ o, v.T @ s1 @ v)
            partial = -.5*o @ oo
            occupied.append(partial @ o.T)
            base.append((oo, vo, vv, partial))
        g = xp.stack(occupied)
        shifts = self.pack([vo*eo for (_, vo, _, _), (_, _, eo, _) in zip(base, self.orbitals)])
        rhs = self._project(f1+self.charge(g+_t(g)))-shifts
        u = self.solve(rhs)
        columns, frames, changes = [], [], []
        for (oo, vo, vv, partial), (o, v, eo, ev), rot in zip(base, self.orbitals, self.split(u)):
            o1 = partial+v @ rot
            v1 = -.5*v @ vv-o @ _t(vo+rot)
            columns.append((o1, v1, oo, vv))
            frames.append((o1 @ o.T+v1 @ v.T) @ self.s)
            changes.append(o1 @ o.T)
        g = xp.stack(changes)
        total = f1+self.charge(g+_t(g))
        residual = float(abs(self._project(total)+self.gap*u-shifts).max())
        self.t = xp.stack(frames)
        self.perturbed = []
        for (o1, v1, oo, vv), (o, v, eo, ev), f in zip(columns, self.orbitals, total):
            foo = o.T @ f @ o-.5*(eo[:, None]+eo)*oo
            fvv = v.T @ f @ v-.5*(ev[:, None]+ev)*vv
            self.perturbed.append((o1, v1, foo, fvv))
        return residual

    def sources(self, amplitudes, trans, trans1):
        """Fixed-amplitude derivative of the TD energy matrix times one root."""
        parts = []
        for (o, v, _, _), (o1, v1, foo, fvv), x, f, f1 in zip(
                self.orbitals, self.perturbed, amplitudes, trans, trans1):
            parts.append(fvv @ x-x @ foo + v.T @ f1 @ o + v.T @ f @ o1 + _t(v1) @ f @ o)
        return self.pack(parts)


class Root:
    """Verify a supplied eigenpair and use one phase-aligned state throughout."""

    def __init__(self, td, state, space, amps, tda, min_gap, root_tol):
        self.space, self.tda = space, tda
        energy = _td_response._energy(td, state)
        x, y = (space.pack([m.T for m in block]) for block in zip(*amps))
        a, b, xp = space.a, space.b, space.xp
        if tda:
            self.residual = float(abs(a @ x-energy*x).max())
            if not self.residual <= root_tol:
                raise RuntimeError(f'TDA eigenvector residual {self.residual:.3g} exceeds {root_tol:.3g}')
            w, u, rank, keep, gap = tda_hessian._spectrum(a, x, energy, min_gap, root_tol)
            phase = xp.sign(x @ u[:, rank])
            self.rest, self.denom = u[:, keep], w[rank]-w[keep]
            x = phase*u[:, rank]
        else:
            self.spectrum = s = _td_resolvent.Spectrum(a, b, energy, x, y, min_gap, root_tol)
            w, rank, gap = s.w, s.rank, s.gap
            self.residual = s.input_residual
            x, y = s.x[:, rank], s.y[:, rank]
        self.energy = float(w[rank])
        if not self.energy > 0.:
            raise ValueError('expected a positive excitation energy')
        self.rank, self.gap, self.vector = rank, gap, x
        self.x, self.y = space.split(x), space.split(y)

    def relax(self, td, solvent, block_size, root_tol, *, extra_source=None):
        xp = self.space.xp
        private = td.copy()
        private.xy = [(tuple(x.T for x in self.x), 0 if self.tda else tuple(y.T for y in self.y))]
        private.converged, private.nstates = np.ones(1, dtype=bool), 1
        private.e = xp.asarray([self.energy])
        fixed, c, occ, keep, amps, tda = excited_population._fixed(private, 1)
        source = None if extra_source is None else extra_source(fixed['transition'].sum(axis=0))
        z, residual, err, w = _utd_response.correction(
            private, 1, c, occ, keep, amps, tda, fixed, solvent=solvent, derivatives=True,
            separate_weights=True, orbital_solver=self.space.solve, block_size=block_size,
            root_tol=root_tol, extra_source=source)
        self.d, self.delta = fixed['ground'], fixed['difference']+z
        self.p, self.w = _t(fixed['transition']), w
        self.orbital_residual, self.root_residual = residual, err

    def excitation(self, trans, trans1):
        space = self.space
        rx = space.sources(self.x, trans, trans1)
        if self.tda:
            dx = ((rx @ self.rest)/self.denom) @ self.rest.T
            err = dx @ space.a-self.energy*dx+rx-space.xp.outer(rx @ self.vector, self.vector)
            return 2*rx @ dx.T, float(abs(err).max())
        ry = space.sources(self.y, _t(trans), _t(trans1))
        dx, dy, _, residual = self.spectrum.solve(rx, ry)
        return 2*(rx @ dx.T+ry @ dy.T), residual

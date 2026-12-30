"""Full active-space CI-ct energy and direct and implicit response terms.

Helmich-Paris et al., PCCP 27, 15331 (2025), Eqs. (89)-(98), with
the long-range terms removed. Pi here is their on-top density / 2.
"""
from math import comb

import numpy as np
from pyscf.fci import direct_spin1

from ._ct_grid import Grid, pair_factor
from ._ct_hvp import kernel
from ._population import array_module, host
from .ct_mcpdft import CUTOFF
from .dcdcas import _Active
from .dcdcas_grad import _eri_sym, _pair, _sym


class LinearizedGrid(Grid):
    """Linearize in the density, its gradient and the on-top pair density.

    Explicit geometry and orbital variations see both the target and
    average sectors. The implicit potential for the reference projector
    uses only the Hessian action on their difference.
    """

    def __init__(self, mol, grids, c, nc, dm, factors, xc, sx, sc, size,
                 target_dm, target_factors, polar):
        xp = array_module(c)
        self.target_dm = target_dm
        self.target_factors = xp.asarray(target_factors)
        self.polar = polar
        super().__init__(mol, grids, c, nc, dm, factors, xc, sx, sc, size)

    def _block(self, atom, ao, weights, dw):
        xp, core = self.xp, self.core
        mo = self.occ.T @ ao[0]
        ok = (mo*(self.dm @ mo)).sum(axis=0) > CUTOFF
        if not bool(ok.any()):
            return
        mo = mo[:, ok]
        ao = xp.ascontiguousarray(ao[:, :, ok])
        a = mo[core:]
        pair = (a[:, None]*a[None]).reshape(self.cas**2, -1)
        nc = 2 * (mo[:core]**2).sum(axis=0)
        psi = self.occ.T @ ao[1:4] if self.xc == 'PBE' else None

        def point(dm, factor):
            d = dm @ mo
            rho = (mo*d).sum(axis=0)
            grad = 2*(d*psi).sum(axis=1) if psi is not None else xp.zeros((3, len(rho)))
            amp = factor @ pair
            pi = .25*nc*(2*rho-nc) + (amp*amp).sum(axis=0)
            return d, rho, grad, pi, amp

        avg = point(self.dm, self.factor)
        target = point(self.target_dm, self.target_factors)
        _, n, grad, pi, _ = avg
        dg = target[2] - grad
        q = n, (grad*grad).sum(axis=0), pi
        dq = target[1]-n, 2*(grad*dg).sum(axis=0), target[3]-pi
        e, de, v, dv = kernel(q, dq, self.xc, self.sx, self.sc, polar=self.polar)
        w = weights[ok]
        self.totals += xp.stack([(w*z).sum() for z in (e, de, n, n*(4*pi > n*n))])
        self.weight += dw[:, :, ok] @ (e+de)

        def push(point, dm, factor, potential, vector, implicit):
            d, rho, _, _, amp = point
            vp = w*potential[2]
            va = w*potential[0] + .5*nc*vp
            delta = 2*va*d
            delta[:core] += (rho-nc)*vp*d[:core]
            pairs = (factor.T @ amp).reshape(self.cas, self.cas, -1)
            delta[core:] += 4*vp*(pairs*a[None]).sum(axis=1)
            variations = [delta]
            half = .5*va*a
            if psi is not None:
                vec = ((w*vector)[:, None]*psi).sum(axis=0)
                delta += 2*(dm @ vec)
                half += vec[core:]
                variations.extend(2*w*g*d for g in vector)
            if implicit:
                self.u += half @ a.T + a @ half.T
                self.w += (pair * vp) @ pair.T
            return variations

        # The target receives f_q. The average receives Hess(f) (q_X-q).
        # The independent GGA variables are the three gradient components.
        first = push(target, self.target_dm, self.target_factors, v, 2*v[1]*grad, False)
        second = push(avg, self.dm, self.factor, dv, 2*(dv[1]*grad + v[1]*dg), True)
        self._orbital_motion(atom, ao, [x+y for x, y in zip(first, second)])


def _potentials(g, dm, k):
    """Coulomb plus k times spin-free exchange."""
    n = len(dm)
    v = g.reshape(n*n, -1) @ dm.ravel()
    if k:
        v += k*(g.transpose(0, 2, 1, 3).reshape(n*n, -1) @ dm.ravel())
    return v.reshape(n, n)


def _pair_density(avg, difference, k):
    t = avg[:, :, None, None] * difference
    if k:
        t += k*t.swapaxes(1, 2)
    return _eri_sym(t)


def _factors(ladder, block, weights, shape):
    pieces = [np.sqrt(w)*pair_factor(ladder, block.nelec, vec.reshape(shape))
              for w, vec in zip(weights, block.ci_cas.T) if w]
    f = np.vstack(pieces)
    return np.linalg.qr(f, mode='r') if len(f) > f.shape[1] else f


def target(ref, block, weights, active, mc, c, state, grids, xc, hyb, hybrid, size,
           gap_tol, info):
    """Diagonalize in all CSFs of the target spin and differentiate one root."""
    xp, h, g, dc, a = ref.xp, ref.h, ref.g, ref.dc, ref.a
    core, n, ne = a.start, active.norb, block.nelec
    shape = tuple(comb(n, m) for m in ne)
    wf = hyb if hybrid == 'mcscf' else 0.
    k = -.5*hyb if hybrid == 'spinfree' else 0.
    alpha, sx = 1.-wf, 1.-hyb
    mean = ref.one
    factors = _factors(active.ladder, block, weights, shape)
    args = (mc.mol, grids, xp.asarray(c), core, mean[:a.stop, :a.stop],
            factors, xc, sx, alpha, size)
    base = Grid(*args)
    potential = _potentials(g, mean, k)
    # Wavefunction hybrids linearly mix the full active Hamiltonian.
    u = alpha*(h + potential)[a, a] + base.u + wf*xp.asarray(active.h)
    w = base.w + wf*g[a, a, a, a]
    e0 = (mc.mol.energy_nuc() + float((mean*h).sum() + .5*alpha*(mean*potential).sum()
                                      + wf*(ref.two*g).sum() - (mean[a, a]*u).sum()
                                      - (ref.two[a, a, a, a]*w).sum())
          + float(sx*base.totals[0] + alpha*base.totals[1]))
    linear = _Active(np.ascontiguousarray(host(_sym(u))), np.ascontiguousarray(host(_eri_sym(w))))
    e, roots = linear.spin_states(ne)
    gap = float(abs(np.delete(e, state)-e[state]).min(initial=np.inf))
    if not gap > gap_tol:
        raise ValueError('non-isolated CI-ct eigenvalue')
    ci = np.ascontiguousarray(roots[:, state].reshape(shape))
    d, t = direct_spin1.make_rdm12(ci, n, ne)
    one = dc.copy()
    one[a, a] = xp.asarray(d)
    grid = LinearizedGrid(*args, one[:a.stop, :a.stop], pair_factor(active.ladder, ne, ci),
                          core == 0 and ne[1] == 0)
    two = alpha*_pair_density(mean, one-.5*mean, k)
    if wf:
        wave = _pair(one-.5*dc, dc)
        wave[a, a, a, a] += .5*xp.asarray(t)
        two += wf*_eri_sym(wave)
    energy = mc.mol.energy_nuc() + float((one*h).sum() + (two*g).sum() +
                                          grid.totals[0] + grid.totals[1])
    residual = abs(energy - (e0 + e[state]))
    if not residual < 1.e-9:
        raise RuntimeError('CI-ct integral and linearization energies disagree')

    # In the full CSF space the normalized target is variational. Only
    # the averaged reference requires a CI response. Its implicit
    # potential is J[Delta] + k K[Delta] plus the on-top Hessian action.
    v = alpha*_potentials(g, one-mean, k)[a, a] + grid.u
    transition = (ref.t1*v).sum(axis=(1, 2)) + (ref.t2*grid.w).sum(axis=(1, 2, 3, 4))
    info.update(linearized_gap=gap, linearization_error=residual,
                implicit_ci_norm=float(xp.linalg.norm(ref.factor * transition)),
                average_xc=float(grid.totals[0]), linear_xc=float(grid.totals[1]),
                electrons=float(grid.totals[2]), fraction_complex=float(grid.totals[3]/grid.totals[2]))
    ref.add_ci(one, two, transition)
    return energy, one, two, grid, ci, e0+e

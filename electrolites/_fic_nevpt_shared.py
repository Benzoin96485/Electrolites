"""Pseudocanonical shared orbitals for the diagonal FIC-NEVPT approximation."""
from math import comb

import numpy as np
from pyscf.fci import direct_spin1, spin_op

from electrolites._mrpt_casscf import ensemble_weights
from electrolites._nevpt2_states import root_vector
from electrolites.mrpt2_ref import FullSpace

# With an unresolved common eigenframe, dropping off-diagonal elements
# of a target Fock operator can give different energies after rotations.
AXIS_GAP = 1.e-7


def _density(mc, h, g, weights):
    a = mc.ncas
    mean = np.zeros((a, a))
    states = []
    for i, w in enumerate(weights):
        ci, ne = root_vector(mc, i)
        if (ci.shape != tuple(comb(a, k) for k in ne) or np.iscomplexobj(ci)
                or not np.isfinite(ci).all() or abs(np.linalg.norm(ci)-1.) > 1.e-9):
            raise ValueError('finite real normalized full CI vectors are required')
        for previous, sector in states:
            if ne == sector and abs(np.vdot(previous, ci)) > 1.e-8:
                raise ValueError('the state average requires orthogonal CAS roots')
        states.append((ci, ne))
        hc = FullSpace(a, ne).apply_2e(h, g, ci)
        if np.linalg.norm(hc-np.vdot(ci, hc)*ci) > 1.e-8:
            raise ValueError('the state average requires converged eigenstates of the CAS integrals')
        ss = spin_op.contract_ss(ci, a, ne)
        if np.linalg.norm(ss-np.vdot(ci, ss)*ci) > 1.e-8:
            raise ValueError('the state average requires spin eigenstates')
        mean += w*direct_spin1.make_rdm1(ci, a, ne)
    return mean


class SharedAxes:
    """Build one ensemble eigenframe and retain diagnostics for the chosen root."""

    def __init__(self, mc):
        self.weights = ensemble_weights(mc)
        self.gap = np.inf
        self.discarded = 0.
        self.eigenvalues = {}
        self.target = {}

    def fock(self, mc, h, g, target, active, density, get_jk):
        # The inactive density and the one-body Hamiltonian cancel from
        # F_bar - F_t. Use the same conventional or fitted J,K as F_t.
        d = _density(mc, h, g, self.weights)-density
        j, k = get_jk(active @ d @ active.T)
        return target+j-.5*k

    def project(self, label, eigenvalues, target):
        """Select the diagonal in this frame, without rotating to the target axes."""
        if label != 'frozen':
            gap = np.min(np.diff(eigenvalues), initial=np.inf)
            if gap <= AXIS_GAP:
                raise ValueError(f'near-degenerate shared {label} Fock axes ({gap:.3g} Eh)')
            self.gap = min(self.gap, gap)
            self.eigenvalues[label] = eigenvalues.copy()
            self.target[label] = target.copy()
            off = target-np.diag(np.diag(target))
            self.discarded = max(self.discarded, np.max(abs(off), initial=0.))
        return np.diag(target).copy()

    def fixed(self, label, x):
        """Pull dE/dP back to h, with all CI roots and MO subspaces fixed."""
        t, e = self.target[label], self.eigenvalues[label]
        # dF_t and dF_bar both equal dh. A rotation of the average axes
        # changes both the target diagonals and the associated projectors.
        p, d = np.diag(t), np.diagonal(x, axis1=1, axis2=2)
        rhs = x*(p[:, None]-p) + t*(d[:, :, None]-d[:, None, :])
        idx = np.arange(len(e))
        out = np.zeros_like(x)
        np.divide(rhs, e[:, None]-e, out=out, where=~np.eye(len(e), dtype=bool))
        out[:, idx, idx] = d
        return out

    def response(self, fock, gradient, frozen, core, end, gap_tol):
        """Symmetric coefficient of dF_bar from each internal orbital torque."""
        w = np.zeros_like(gradient)
        for label, part in (('core', slice(frozen, core)), ('virtual', slice(end, None))):
            e = self.eigenvalues[label]
            if not np.allclose(fock[part, part], np.diag(e), atol=1.e-9, rtol=0.):
                raise ValueError(f'the shared {label} axes changed after the energy solve')
            if np.min(np.diff(e), initial=np.inf) <= gap_tol:
                raise ValueError(f'near-degenerate shared {label} axes in the response')
            # G_ji multiplies kappa_ji for j > i. Both symmetric entries
            # of dF_bar carry half the coefficient after contraction.
            j, i = np.tril_indices(len(e), -1)
            x, y = j+part.start, i+part.start
            v = .5*gradient[:, x, y]/(e[i]-e[j])
            w[:, x, y] = w[:, y, x] = v
        return w

    def info(self):
        return dict(weights=self.weights.copy(), axis_gap=float(self.gap),
                    max_off_diagonal=float(self.discarded),
                    eigenvalues={k: v.copy() for k, v in self.eigenvalues.items()})

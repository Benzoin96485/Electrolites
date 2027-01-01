"""Site-resolved moments and correlations in a coupled spin-orbit manifold.

Units are K, T, cm^-1, mu_B and cm^3/mol. Exchange is -Q_i.J_ij.Q_j.
See docs/M3_POLY_ANISO_LOCAL.md.
"""
from dataclasses import dataclass

import numpy as np

from . import aniso
from .aniso import KB_CM, MOLAR, MUB_CM
from .aniso_zeem import _blocks
from .aniso_zeeman import _divided


@dataclass(frozen=True)
class States:
    """Block-averaged local observables. Arrays start with block and site."""
    energies_cm: np.ndarray
    sizes: np.ndarray
    density: tuple
    moment_mu_b: np.ndarray
    spin: np.ndarray
    orbital: np.ndarray

    @property
    def populations(self):
        """Tuple of arrays (blocks, local levels) in the supplied site bases."""
        return tuple(rho.diagonal(axis1=-2, axis2=-1).real for rho in self.density)

    @property
    def total_angular_momentum(self):
        return self.spin + self.orbital


@dataclass(frozen=True)
class Response:
    """Thermal response. Tensor axes are (site i, site j, component a, component b)."""
    free_energy_cm: float
    moment_mu_b: np.ndarray
    spin: np.ndarray
    orbital: np.ndarray
    susceptibility_cm3_mol: np.ndarray
    exchange_mean: np.ndarray
    correlation: np.ndarray

    @property
    def uniform_cm3_mol(self):
        """dM_i/dB for a uniform perturbation, with the cgs molar conversion."""
        return self.susceptibility_cm3_mol.sum(axis=1)

    @property
    def connected(self):
        return self.correlation - np.einsum('ia,jb->ijab', self.exchange_mean, self.exchange_mean)

    def exchange_gradient(self, i, j):
        """Derivative of the absolute free energy w.r.t. the 3x3 J_ij in cm^-1."""
        if (not all(isinstance(k, (int, np.integer)) and not isinstance(k, bool)
                    and 0 <= k < len(self.spin) for k in (i, j)) or i == j):
            raise ValueError('give two distinct site indices')
        return -self.correlation[i, j].copy()


def _single_site(u, site, dims):
    """Coefficients (state, local basis, spectator basis)."""
    z = u.T.reshape((u.shape[1], *dims))
    return np.moveaxis(z, site+1, 1).reshape(len(z), dims[site], -1)


def _density(z, weights):
    return np.einsum('k,kis,kjs->ij', weights, z, z.conj(), optimize=True)


def _expect(rho, op):
    return np.einsum('...ij,aji->...a', rho, op).real


def _transform(z, op):
    """Matrix elements in the coupled basis, without a pair operator."""
    action = np.einsum('aij,kjs->akis', op, z, optimize=True)
    return z.reshape(len(z), -1).conj() @ action.reshape(3, len(z), -1).swapaxes(-1, -2)


class Cluster:
    """A dense product Hamiltonian with independent site probes, at zJ = 0.

    Construction takes the same arguments as aniso.couple. The optional
    independent high-state correction affects only thermal observables.
    The absolute energy zero is the sum of isolated site ground energies.
    """

    def __init__(self, centers, exchange=(), *, dipolar=False, excited=True, max_states=4096):
        centers, local, ops, h = aniso._product_hamiltonian(centers, exchange, dipolar, max_states)
        self.h0_cm = h
        self.dims = tuple(c.nstates for c in centers)
        self._models = tuple(local)
        self._ops = tuple(ops)
        self._corrections = []
        if excited:
            for i, (c, m) in enumerate(zip(centers, local)):
                if c.nstates < len(c.model.energies_cm):
                    self._corrections.append((i, c.model, m))

    def _solve(self, field):
        b = aniso._real_grid(field)
        if b.shape not in ((3,), (len(self.dims), 3)):
            raise ValueError('give one three-vector or one per site')
        b = np.broadcast_to(b, (len(self.dims), 3))
        h = self.h0_cm.copy()
        for i, (m, v) in enumerate(zip(self._models, b)):
            if np.any(v):
                op = MUB_CM*np.einsum('a,aij->ij', v, m.moment)
                h += aniso._embed(op, [i], self.dims)
        e, u = np.linalg.eigh(h)
        return b, e, u

    def states(self, field=(0., 0., 0.), *, tol_cm=0.):
        """Local reduced densities averaged over entire degenerate levels.

        For nonzero tol_cm, also group levels within this energy diameter.
        Energies reported per block are centroids.
        """
        tol = aniso._real_grid(tol_cm)
        if tol.ndim or tol < 0:
            raise ValueError('give a nonnegative energy tolerance')
        _, e, u = self._solve(field)
        threshold = max(float(tol), 16*np.finfo(float).eps*max(1., abs(e).max()))
        blocks = list(_blocks(e, threshold))
        starts = np.array([g.start for g in blocks])
        sizes = np.array([g.stop-g.start for g in blocks])
        density, moment, spin, orbital = [], [], [], []
        for i, m in enumerate(self._models):
            z = _single_site(u, i, self.dims)
            rho = z @ z.conj().swapaxes(1, 2)
            rho = np.add.reduceat(rho, starts, axis=0)/sizes[:, None, None]
            density.append(rho)
            moment.append(_expect(rho, -m.moment))
            spin.append(_expect(rho, m.spin))
            orbital.append(_expect(rho, m.orbital))
        return States(np.add.reduceat(e, starts)/sizes, sizes, tuple(density),
                      np.stack(moment, axis=1), np.stack(spin, axis=1), np.stack(orbital, axis=1))

    def principal_axis(self, size=2, *, tol=1.e-8):
        """Largest principal magnetic axis of a complete low-energy subspace.

        Reject a split degeneracy or an ambiguous top axis. The component of
        largest magnitude is chosen positive. No field is applied implicitly.
        """
        _, e, u = self._solve(np.zeros(3))
        if (not isinstance(size, (int, np.integer)) or not 2 <= size <= len(e)
                or (size < len(e) and e[size]-e[size-1] <= 1.e-8)):
            raise ValueError('choose at least two states and keep full degenerate levels')
        tol = aniso._real_grid(tol)
        if tol.ndim or tol < 0:
            raise ValueError('give a nonnegative tolerance')
        m = sum(_transform(_single_site(u[:, :size], i, self.dims), model.moment)
                for i, model in enumerate(self._models))
        m -= np.trace(m, axis1=1, axis2=2)[:, None, None]*np.eye(size)/size
        gram = np.einsum('aij,bji->ab', m, m).real
        w, axis = np.linalg.eigh(gram)
        if w[-1]-w[-2] <= max(1., w[-1])*tol:
            raise ValueError('the largest magnetic axis is not unique')
        n = axis[:, -1]
        return n*np.sign(n[np.argmax(abs(n))])

    def response(self, temperature, field=(0., 0., 0.)):
        """Moments and local-field susceptibility, including cross-site blocks.

        Correlations use the operators in the exchange Hamiltonian. For a
        repeated site, their Hermitian symmetrization is returned. Independent
        excited-site corrections have no J dependence and leave these unchanged.
        """
        t = aniso._temperature(temperature)
        kt = KB_CM*t
        b, e, u = self._solve(field)
        p = np.exp(-(e-e[0])/kt)
        free = e[0]-kt*np.log(p.sum())
        p /= p.sum()
        ns = len(self.dims)
        spin, orbital, q = np.empty((3, ns, 3))
        projected = np.empty((ns, 3, len(e), len(e)), complex)
        for i, m in enumerate(self._models):
            z = _single_site(u, i, self.dims)
            rho = _density(z, p)
            spin[i] = _expect(rho, m.spin)
            orbital[i] = _expect(rho, m.orbital)
            q[i] = _expect(rho, self._ops[i])
            projected[i] = _transform(z, self._ops[i])
        flat = projected.reshape(ns*3, -1)
        corr = ((projected*p).reshape(ns*3, -1) @ flat.conj().T).real
        corr = corr.reshape(ns, 3, ns, 3).transpose(0, 2, 1, 3)
        for i, m in enumerate(self._models):
            projected[i] = _transform(_single_site(u, i, self.dims), m.moment)
        moment = -orbital - aniso.GE*spin
        weights = np.maximum(p[:, None], p)*_divided(abs(e[:, None]-e), kt)
        # Center before contracting to avoid subtracting two O(1/T)
        # terms for a nearly saturated moment.
        idx = np.arange(len(e))
        projected[:, :, idx, idx] += moment[:, :, None]
        projected *= np.sqrt(weights)
        flat = projected.reshape(ns*3, -1)
        chi = (flat @ flat.conj().T).real
        chi = chi.reshape(ns, 3, ns, 3).transpose(0, 2, 1, 3)*MOLAR*MUB_CM

        for i, high, low in self._corrections:
            for sign, model in ((1, high), (-1, low)):
                # Match the isolated full-minus-truncated terms of couple().
                h = np.diag(model.energies_cm) + MUB_CM*np.einsum('a,aij->ij', b[i], model.moment)
                operators = np.concatenate((model.moment, model.spin))
                _, _, f, mean, r = aniso._thermal_response(h, operators, kt)
                free += sign*f
                moment[i] -= sign*mean[:3]
                spin[i] += sign*mean[3:]
                orbital[i] += sign*(mean[:3]-aniso.GE*mean[3:])
                chi[i, i] += sign*r[:3, :3]*MOLAR*MUB_CM
        return Response(float(free), moment, spin, orbital, chi, q, corr)

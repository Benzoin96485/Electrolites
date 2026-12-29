"""CNDO, INDO and ZINDO valence Hamiltonians and molecular properties.

Use a PySCF Mole to supply geometry (in bohr internally), charge and spin.
The driver constructs its own orthonormal valence basis. It does not use
the Gaussian basis or AO integrals attached to the input molecule.
"""
from collections.abc import Mapping
from numbers import Real

import numpy as np

from ._ndo_integrals import gamma, one_center, resonance
from ._ndo_parameters import parameters as _parameters, parse_method
from ._ndo_scf import _ValenceSCF
from ._population import host

_CHANNELS = {f'{left}{right}_{name}': (i, j, m)
             for i, left in enumerate('SPD') for j, right in enumerate('SPD') if i <= j
             for m, name in enumerate(('SIGMA', 'PI', 'DELTA')[:i+1])}


def _interaction_factors(entries, pp_sigma, pp_pi):
    if entries is None:
        return {}
    if not isinstance(entries, Mapping):
        raise ValueError('expected a mapping of interaction factors')
    factors = {}
    for name, value in entries.items():
        key = name.upper() if isinstance(name, str) else None
        if (key not in _CHANNELS or not isinstance(value, Real)
                or isinstance(value, bool) or not np.isfinite(value)):
            raise ValueError(f'invalid interaction factor {name!r}')
        channel = _CHANNELS[key]
        if (channel in factors or (key == 'PP_SIGMA' and pp_sigma is not None)
                or (key == 'PP_PI' and pp_pi is not None)):
            raise ValueError(f'duplicate interaction factor {name}')
        factors[channel] = float(value)
    return factors


def _scale(name, x, default):
    if x is None:
        return default
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be a positive finite number')
    return float(x)


class NDO(_ValenceSCF):
    """Closed- or open-shell CNDO, INDO, ZINDO with variants /1, /2, /S.

    Parameter overrides are per element. Supply energies in eV (positive
    beta convention), exponents in inverse bohr and occupations in electrons.
    For example, ``parameters={'O': {'us': -30.0}}``. The dimensionless
    ``interaction_factors={'PD_PI': 0.8}`` scales just the p-d pi resonance
    channel in either bond orientation. The /S variant uses
    Mataga–Nishimoto interpolation. The other variants integrate spherical
    Slater distributions. GPU mode keeps the valence SCF and integrals on
    device. Integral construction and gradients run on the CPU.
    """

    def __init__(self, mol, method='CNDO/2', *, unrestricted=None, backend='cpu',
                 parameters=None, pp_sigma=None, pp_pi=None, fgamma=None,
                 interaction_factors=None):
        self.method = parse_method(method)
        spectrum = self.method.endswith('/S')
        if not spectrum and fgamma is not None:
            raise ValueError('fgamma is specific to the /S variants')
        self.fgamma = _scale('fgamma', fgamma, 1.2)
        self._factors = _interaction_factors(interaction_factors, pp_sigma, pp_pi)
        self.pp_scale = (
            _scale('pp_sigma', pp_sigma, 1.267 if spectrum and self.method != 'CNDO/S' else 1.),
            _scale('pp_pi', pp_pi, .585 if spectrum else 1.))
        self._init_scf(mol, backend, parameters, unrestricted)
        if not spectrum and any(a.nbf > 4 for a in self._atoms):
            # Metal valence shells can leave several nearly independent
            # slow density modes even close to a stationary point (RhH).
            self.diis_space = 18
            self.damp = .8

    def _atom(self, symbol):
        return _parameters(symbol, self.method, self.parameters.get(symbol))

    def _resonance(self, a, b, vector, derivative=True):
        return resonance(a, b, vector, self.pp_scale, factors=self._factors, derivative=derivative)

    def _reset_integrals(self):
        self._local = []
        edges = np.cumsum([0]+[a.nbf for a in self._atoms])
        self._slices = [slice(lo, hi) for lo, hi in zip(edges, edges[1:])]
        self._neutral = np.concatenate([np.array(a.population)[a.angular]/(2*a.angular+1)
                                        for a in self._atoms])

    def _pairs(self):
        for j, b in enumerate(self._atoms):
            for i, a in enumerate(self._atoms[:j]):
                vector = self._coords[j]-self._coords[i]
                r = np.linalg.norm(vector)
                if r < 1.e-6:
                    raise ValueError('NDO: coincident nuclei')
                yield i, j, a, b, self._slices[i], self._slices[j], vector, r

    def _build(self):
        if self._hcore is not None:
            return
        if 8.e-6*(32+4*self.diis_space)*self.nao**2 > self.max_memory:
            raise MemoryError('NDO: integral and SCF workspace exceeds max_memory')
        xp = self._xp
        h = np.zeros((self.nao, self.nao))
        g = np.zeros_like(h)
        nuc = 0.
        for _, _, a, b, left, right, vector, r in self._pairs():
            ab, _ = gamma(a, b, r, self.fgamma)
            hab, _ = self._resonance(a, b, vector, derivative=False)
            g[left, right], g[right, left] = ab, ab.T
            h[left, right], h[right, left] = hab, hab.T
            nuc += a.core*b.core/r
        # Monopole attraction to the other neutral cores. On-site terms
        # are included in U, so add their repulsions only afterwards.
        h[np.diag_indices(self.nao)] = -g @ self._neutral
        groups = {}
        for a, sl in zip(self._atoms, self._slices):
            g[sl, sl], v = one_center(a)
            h[sl, sl] += np.diag(np.array(a.u)[a.angular])
            if v is not None:
                groups.setdefault(a, []).append(np.arange(sl.start, sl.stop))
        self._local = [(xp.asarray(ids), xp.asarray(one_center(a)[1]))
                       for a, ids in groups.items()]
        self._eri = xp.asarray(g)
        self._hcore = xp.asarray(h)
        self._nuc = float(nuc)

    def _veff(self, spins):
        # F_pq = H_pq + delta_pq sum_r gamma_pr D_rr - gamma_pq D^spin_pq
        # plus the non-monopole part of the one-centre ERIs, batched by species.
        xp = self._xp
        v = -self._eri*spins
        indices = xp.arange(self.nao)
        v[:, indices, indices] += self._eri @ (self._fac*spins[:, indices, indices].sum(0))
        for ids, eri in self._local:
            row, col = ids[:, :, None], ids[:, None, :]
            d = spins[:, row, col]
            j = xp.einsum('pqrs,ars->apq', eri, self._fac*d.sum(axis=0))
            k = xp.einsum('prqs,tars->tapq', eri, d)
            v[:, row, col] += j-k
        return v

    def _mo_eri(self, c1, c2, c3, c4):
        xp = self._xp

        def products(a, b):
            return (a[:, :, None]*b[:, None, :]).reshape(self.nao, -1)

        out = products(c1, c2).T @ self._eri @ products(c3, c4)
        for ids, eri in self._local:
            def pairs(a, b):
                return xp.einsum('api,aqj->apqij', a[ids], b[ids]).reshape(
                    len(ids), ids.shape[1]**2, -1)
            v = eri.reshape((ids.shape[1]**2,)*2)
            out += ((pairs(c1, c2).transpose(0, 2, 1) @ v) @ pairs(c3, c4)).sum(axis=0)
        return out.reshape(c1.shape[1], c2.shape[1], c3.shape[1], c4.shape[1])

    def _guess(self):
        # Preserve a spin-neutral atomic starting potential. The first
        # diagonalization imposes charge and multiplicity.
        d = self._xp.diag(self._xp.asarray(self._neutral))*.5
        return self._xp.stack([d]*len(self._occupied))

    def gradient(self):
        """Analytic Cartesian total energy derivative in hartree/bohr."""
        if not self.converged:
            raise ValueError('NDO: converge the SCF before computing a gradient')
        spins = host(self._spins(self.make_rdm1()))
        total = self._fac*spins.sum(axis=0)
        population = total.diagonal()
        delta = population-self._neutral
        grad = np.zeros_like(self._coords)
        for i, j, a, b, left, right, vector, r in self._pairs():
            _, dh = self._resonance(a, b, vector)
            _, dg = gamma(a, b, r, self.fgamma)
            weight = (np.outer(delta[left], delta[right])
                      - np.outer(self._neutral[left], self._neutral[right])
                      - self._fac*(spins[:, left, right]**2).sum(axis=0))
            term = 2*np.einsum('xpq,pq->x', dh, total[left, right])
            term += (np.sum(dg*weight)-a.core*b.core/r**2)*vector/r
            grad[j] += term
            grad[i] -= term
        return grad

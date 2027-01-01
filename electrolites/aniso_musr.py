"""Coherent positive-muon spin polarization in a finite spin cluster.

Cyclic MHz, tesla, angstrom and microseconds. All sites except the
implanted spin are initially unpolarized. See docs/M3_ANISO_MUSR.md.
"""
from dataclasses import dataclass
from math import prod

import numpy as np

from . import aniso, aniso_hyperfine_epr as hf, aniso_nuclear_bath as nb
from .aniso_endor import MUB_MHZ_T, _scalar
from .aniso_ins import _real

GAMMA_MU_MHZ_T = 135.538817
_PAULI = 2*aniso._spin(.5)


def _axis(value, name):
    axis = nb._real(value, (3,), name)
    if abs(np.linalg.norm(axis)-1.) > 1.e-10:
        raise ValueError(f'{name} must be a unit vector')
    return axis


def _xp(backend):
    if backend == 'cpu':
        return np
    if backend == 'gpu':
        import cupy
        return cupy
    raise ValueError('backend must be cpu or gpu')


def _host(xp, a):
    return a if xp is np else xp.asnumpy(a)


@dataclass(frozen=True)
class Site:
    """Bath spin with signed gamma[field,spin] in MHz/T and optional I.Q.I."""
    spin: float
    gamma_mhz_t: object
    q_mhz: object = None


@dataclass(frozen=True)
class Signal:
    """Diagonal part plus Re[sum amplitudes_j exp(-2*pi*i*gap_j*t)].

    The diagonal term alone need not contain all time-independent
    weight when there are degenerate eigenvalues.
    """
    diagonal: float
    gaps_mhz: np.ndarray
    amplitudes: np.ndarray

    def evaluate(self, times_us, *, backend='cpu'):
        """Return the real polarization at each time after implantation."""
        t = np.atleast_1d(_real(times_us, 'times_us'))
        if t.ndim != 1 or np.any(t < 0.):
            raise ValueError('give nonnegative times in a vector')
        xp = _xp(backend)
        gaps = xp.asarray(self.gaps_mhz)
        amp = xp.asarray(self.amplitudes)
        transverse = np.iscomplexobj(self.amplitudes)
        result = xp.empty(t.size)
        batch = max(1, (2**23 if backend == 'gpu' else 2**20)//len(gaps))
        for start in range(0, t.size, batch):
            part = result[start:start+batch]
            phase = xp.asarray(2*np.pi*t[start:start+batch, None])*gaps
            part[:] = self.diagonal+xp.cos(phase) @ amp.real
            if transverse:
                part += xp.sin(phase) @ amp.imag
        return _host(xp, result)


def _add(h, local, sites, dims):
    """Embed a one- or two-spin term without allocating a full Kronecker product."""
    order = [*sites, *(i for i in range(len(dims)) if i not in sites)]
    mapping = np.arange(len(h)).reshape(dims).transpose(order).reshape(len(local), -1)
    i, j = np.nonzero(local)
    h[mapping[i], mapping[j]] += local[i, j, None]


def _operator(xp, vectors, axis):
    """Transform a muon Pauli operator into the energy basis."""
    sigma = xp.asarray(np.einsum('a,aij->ij', axis, _PAULI))
    v = sigma @ vectors.reshape(2, -1)
    return vectors.conj().T @ v.reshape(vectors.shape)


class Cluster:
    """A positive muon (index zero) and initially mixed spins (one onwards).

    Each entry (i, j, J) of pairs_mhz contributes +I_i.J.I_j. Site
    gyromagnetic ratios include sign, so an electron has negative
    gamma. Scalar or diagonal inputs represent isotropic or principal
    tensors in the common Cartesian frame.
    """

    def __init__(self, sites=(), pairs_mhz=(), *, max_states=2048):
        sites = (Site(.5, GAMMA_MU_MHZ_T), *sites)
        self._dims = tuple(hf._dimension(s.spin) for s in sites)
        self.dimension = prod(self._dims)
        if self.dimension > nb._integer(max_states, 'max_states'):
            raise ValueError(f'need {self.dimension} states, exceeds max_states')
        spins = [aniso._spin(s.spin) for s in sites]
        self._zeeman = []
        h = np.zeros((self.dimension, self.dimension), complex)
        for i, (s, spin) in enumerate(zip(sites, spins, strict=True)):
            gamma = hf._tensor(s.gamma_mhz_t, 'gamma')
            self._zeeman.append(-np.einsum('ab,bij->aij', gamma, spin))
            if s.q_mhz is not None:
                _add(h, hf._quadratic(spin, s.q_mhz, 'Q'), [i], self._dims)
        seen = set()
        moment = 0.
        for i, j, tensor in pairs_mhz:
            aniso._check_pair(i, j, len(sites), seen, 'pairs_mhz')
            a = hf._tensor(tensor, 'J')
            block = np.einsum('ab,aij,bkl->ikjl', a, spins[i], spins[j])
            _add(h, block.reshape(self._dims[i]*self._dims[j], -1), [i, j], self._dims)
            if i == 0 or j == 0:
                spin = sites[i+j].spin
                moment += spin*(spin+1)*np.sum(a*a)/9.
        self._h = h
        # P_powder(t) = 1 - second_moment_per_us2 * t**2 + ...
        self.second_moment_per_us2 = float(moment*(2*np.pi)**2)

    @classmethod
    def dipolar(cls, sites, positions_angstrom, *, max_states=2048):
        """Full point dipoles among all sites, with muon position first.

        The site list excludes the muon. Use scalar signed gyromagnetic
        ratios here. For general tensors supply explicit pairs_mhz.
        """
        sites = tuple(sites)
        gamma = [GAMMA_MU_MHZ_T, *(_scalar(s.gamma_mhz_t, 'gamma') for s in sites)]
        pairs = nb.dipolar_pairs(np.array(gamma)/nb.MU_N_MHZ_T, positions_angstrom)
        return cls(sites, pairs, max_states=max_states)

    @classmethod
    def muonium(cls, a_mhz, *, g=aniso.GE, nuclei=(), extra_pairs_mhz=(), max_states=2048):
        """Include a spin-half electron with +S.A.I_mu and optional nuclei.

        Use g[field,spin] and hf.Nucleus objects, e.g. the g and nuclei
        of aniso_radical_pair.Radical.from_kramers. In extra_pairs_mhz
        indices are muon 0, electron 1, nuclei 2 onwards.
        """
        sites = [Site(.5, -MUB_MHZ_T*hf._tensor(g, 'electron g'))]
        pairs = [(1, 0, a_mhz)]
        for i, n in enumerate(nuclei, 2):
            sites.append(Site(n.spin, nb.MU_N_MHZ_T*_scalar(n.g_n, 'g_n'), n.q_mhz))
            pairs.append((1, i, n.a_mhz))
        return cls(sites, [*pairs, *extra_pairs_mhz], max_states=max_states)

    @classmethod
    def from_kramers(cls, tensors, muon_atom, *, spins=None, quadrupoles=None,
                     extra_pairs_mhz=(), max_states=2048):
        """Use a fixed H proxy for the muon in a projected Kramers doublet.

        tensors is a kramers_tensors result including the proxy. Rescale
        the proxy hyperfine from its actual signed g factor to gamma_mu.
        spins maps additional atom indices to nuclear spins. The order
        after (mu,e) follows spins. All tensors retain the same doublet
        gauge. No atomic relaxation or vibrational averaging is inferred.
        """
        i = nb._integer(muon_atom, 'muon_atom', 0)
        spins = {} if spins is None else spins
        q = {} if quadrupoles is None else quadrupoles
        if (i not in tensors.hyperfine or tensors.isotopes[i][0] != 1
                or i in spins or not set(q).issubset(spins)
                or not set(spins).issubset(tensors.hyperfine)):
            raise ValueError('provide one H proxy and separate nuclear atom indices')
        gamma = _scalar(tensors.isotopes[i][1], 'proxy g factor')*nb.MU_N_MHZ_T
        if not gamma:
            raise ValueError('H proxy needs a nonzero g factor')
        a = tensors.hyperfine[i].matrix.T*(GAMMA_MU_MHZ_T/gamma)
        nuclei = [hf.Nucleus(spin, tensors.isotopes[j][1],
                             tensors.hyperfine[j].matrix.T, q.get(j)) for j, spin in spins.items()]
        return cls.muonium(a, g=tensors.g.matrix, nuclei=nuclei,
                           extra_pairs_mhz=extra_pairs_mhz, max_states=max_states)

    def hamiltonian(self, field_t=(0., 0., 0.)):
        """Return H/h in cyclic MHz, with the muon as the outermost spin."""
        field = nb._real(field_t, (3,), 'field_t')
        h = self._h.copy()
        if np.any(field):
            for i, operators in enumerate(self._zeeman):
                _add(h, np.einsum('a,aij->ij', field, operators), [i], self._dims)
        return h

    def spectrum(self, field_t=(0., 0., 0.), *, preparation=None, detector=None,
                 powder=False, backend='cpu'):
        """Polarization modes in a fixed field or exact zero-field powder average.

        Specify unit preparation and detection vectors, default z and
        parallel. The powder option averages the longitudinal signal
        over all directions and requires zero field.
        """
        field = nb._real(field_t, (3,), 'field_t')
        if powder and (np.any(field) or preparation is not None or detector is not None):
            raise ValueError('powder requires zero field and no explicit axes')
        if powder:
            axes = np.eye(3)
        else:
            axis = [0., 0., 1.] if preparation is None else preparation
            axes = [_axis(axis, 'preparation')]
        if detector is not None:
            detector = _axis(detector, 'detector')
        xp = _xp(backend)
        h = self.hamiltonian(field)
        if xp is np:
            energies, vectors = np.linalg.eigh(h)
        else:
            import cupyx
            with cupyx.errstate(linalg='raise'):
                energies, vectors = xp.linalg.eigh(xp.asarray(h))
        weights = 0.
        for axis in axes:
            prepared = _operator(xp, vectors, axis)
            if detector is None:
                weights += abs(prepared)**2
            else:
                weights += prepared*_operator(xp, vectors, detector).conj()
        weights /= len(axes)*self.dimension
        i, j = xp.tril_indices(self.dimension, -1)
        return Signal(float(xp.trace(weights).real),
                      _host(xp, energies[i]-energies[j]), _host(xp, 2*weights[i, j]))

    def polarization(self, times_us, field_t=(0., 0., 0.), *, preparation=None,
                     detector=None, powder=False, backend='cpu'):
        """Muon polarization, without decay counting, background or timing response."""
        modes = self.spectrum(field_t, preparation=preparation, detector=detector,
                              powder=powder, backend=backend)
        return modes.evaluate(times_us, backend=backend)

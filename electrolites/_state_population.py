"""Analysis of paired correlated state densities and ordered transitions."""
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from . import excited_population
from ._population import array_module, host
from .eom_tracking import Selection


def _metric(mol, xp):
    overlap = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    e, v = xp.linalg.eigh(overlap)
    if float(e.min()) <= 1e-12:
        raise ValueError('linearly dependent AO basis')
    w = xp.sqrt(e)
    return overlap, (v*w) @ v.T, (v/w) @ v.T


def _spin(d, spin_resolved):
    if not isinstance(spin_resolved, (bool, np.bool_)):
        raise ValueError('spin_resolved must be boolean')
    return d if spin_resolved else d.sum(axis=0)


def _transpose(a):
    return a.swapaxes(-1, -2)


class NDO(NamedTuple):
    """Signed occupations and AO coefficients of the difference density."""

    occupations: object
    coefficients: object

    def split(self):
        """Return positive attachment and detachment AO matrices."""
        w, c = self
        return tuple((c * (sign*w).clip(min=0)[..., None, :]) @ _transpose(c)
                     for sign in (1, -1))


class NTO(NamedTuple):
    """Raw singular values, hole and particle coefficients in the AO basis."""

    singular_values: object
    hole: object
    particle: object


@dataclass(frozen=True)
class State:
    """A single root. All six densities are spin pairs in the full AO basis.

    ground and excited are the default densities for this method. For
    EOM they include amplitude and orbital response. For ADC they are
    identical to fixed_ground and fixed_excited. The fixed pair always
    omits orbital relaxation.
    The two ordered transition densities are independent of this choice.
    index is zero based. Energies are in Eh.
    """

    mol: object
    index: int
    energy: float
    excitation: float
    f: float
    ground: object
    excited: object
    fixed_ground: object
    fixed_excited: object
    dm_0k: object
    dm_k0: object
    selection: Selection | None = None
    method: str = 'EOM-EE-CCSD'

    def __post_init__(self):
        # A failed response must never advance a tracker to an invalid state.
        if not np.isfinite([self.energy, self.excitation, self.f]).all():
            raise ValueError('state energies and oscillator strength must be finite')
        xp = array_module(self.ground)
        shape = (2, self.mol.nao, self.mol.nao)
        blocks = (self.ground, self.excited, self.fixed_ground, self.fixed_excited,
                  self.dm_0k, self.dm_k0)
        if any(d.shape != shape or d.dtype.kind == 'c' or array_module(d) is not xp
               for d in blocks):
            raise ValueError('expected real AO spin pairs on one backend')
        if not bool(xp.stack([xp.isfinite(d).all() for d in blocks]).all()):
            raise ValueError('state and transition densities must be finite')

    def to_cpu(self):
        """Copy the density data to the host for NumPy analysis."""
        keys = ('ground', 'excited', 'fixed_ground', 'fixed_excited', 'dm_0k', 'dm_k0')
        return replace(self, **{k: host(getattr(self, k)) for k in keys})

    def _relax(self, relaxed):
        if relaxed is None:
            return self.method == 'EOM-EE-CCSD'
        if not isinstance(relaxed, (bool, np.bool_)):
            raise ValueError('relaxed must be boolean')
        if relaxed and self.method != 'EOM-EE-CCSD':
            raise NotImplementedError('orbital relaxation for this method')
        return relaxed

    def _pair(self, relaxed):
        if relaxed:
            return self.ground, self.excited
        return self.fixed_ground, self.fixed_excited

    def _ndo(self, diff, spin_resolved, root, inverse):
        xp = array_module(diff)
        d = root @ _spin(diff, spin_resolved) @ root
        w, v = xp.linalg.eigh((d + _transpose(d)) * .5)
        return NDO(w, inverse @ v)

    def ndo(self, *, relaxed=None, spin_resolved=False):
        """Diagonalize excited minus ground in the orthonormal AO basis."""
        relaxed = self._relax(relaxed)
        ground, excited = self._pair(relaxed)
        _, root, inverse = _metric(self.mol, array_module(ground))
        return self._ndo(excited - ground, spin_resolved, root, inverse)

    def nto(self, direction='0k', *, spin_resolved=False):
        """SVD of the full ordered transition, with a common hole convention.

        Reconstruct D_0k or D_k0.T as particle @ diag(singular_values) @ hole.T.
        Values include the normalization of the corresponding EOM vector.
        """
        if direction not in ('0k', 'k0'):
            raise ValueError("direction must be '0k' or 'k0'")
        d = self.dm_0k if direction == '0k' else _transpose(self.dm_k0)
        xp = array_module(d)
        _, root, inverse = _metric(self.mol, xp)
        u, w, vh = xp.linalg.svd(root @ _spin(d, spin_resolved) @ root)
        return NTO(w, inverse @ _transpose(vh), inverse @ u)

    def analyze(self, *, methods=('mulliken', 'lowdin'), relaxed=None, spin_resolved=False,
                grids=None, level=3, proatoms='auto', block_size=32768):
        """Return host atomic populations for the selected density convention.

        The attachment/detachment split uses the spin sum by default.
        spin_resolved=True splits alpha and beta separately. Charges and
        signed spin populations always use the two original spin blocks.
        """
        methods = excited_population._methods(methods, block_size)
        relaxed = self._relax(relaxed)
        ground, excited = self._pair(relaxed)
        xp = array_module(ground)
        overlap, root, inverse = _metric(self.mol, xp)
        ndo = self._ndo(excited - ground, spin_resolved, root, inverse)
        a, d = ndo.split()
        if not spin_resolved:
            a, d = a[None], d[None]
        # Keep the unsymmetrized matrices for the two SVDs. Symmetrize
        # only the copy used for the atomic partition.
        trans = xp.concatenate((self.dm_0k, self.dm_k0))
        stack = xp.concatenate((ground, excited, .5*(trans + _transpose(trans)), a, d))
        result = dict(method=self.method, index=self.index, energy=self.energy,
                      excitation=self.excitation, f=self.f,
                      backend='cpu' if xp is np else 'gpu', density='relaxed' if relaxed else 'fixed',
                      spin_resolved=spin_resolved, weight=float(ndo.occupations.clip(min=0).sum()))
        z = self.mol.atom_charges()
        for method, p, model in excited_population._partitions(
                self.mol, stack, xp, methods, lambda: overlap, grids, level, block_size,
                proatoms, root=root):
            pairs = p[:8].reshape(4, 2, -1)
            g, e, t0, tk = pairs.sum(axis=1)
            sg, se, s0, sk = pairs[:, 0] - pairs[:, 1]
            pos, neg = p[8:].reshape(2, -1, self.mol.natm)
            table = dict(ground_charges=z-g, charges=z-e, delta_charges=g-e,
                         ground_spin=sg, spin=se, delta_spin=se-sg,
                         attachment=pos.sum(axis=0), detachment=neg.sum(axis=0),
                         transition_0k=t0, transition_k0=tk,
                         transition_0k_spin=s0, transition_k0_spin=sk)
            if spin_resolved:
                table.update(attachment_spin=pos[0]-pos[1], detachment_spin=neg[0]-neg[1])
            if method == 'hirshfeld':
                table['proatoms'] = model
            result[method] = table
        return result

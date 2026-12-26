"""RHF IP/EA-EOM-CCSD from DLPNO amplitudes in their own pair frames.

The direct CPU action builds one occupied strip at a time. The optional
projected action caches the retained couplings on host or device. Both
paths solve the same fixed-T projected equations. See docs/M3_LOCAL_EOM_PAIR.md.
"""
import numpy as np

from . import local_eom as le, local_eom_ri as ri
from ._local_eom_pair_direct import Direct
from ._local_eom_pair_reference import PairDressed, PairReference, from_dlpno
from ._local_eom_space import _array, _sector


__all__ = ['PairReference', 'Problem', 'from_dlpno']


class Problem(ri.Problem):
    """Projected EOM equations with no back-transformed global T2.

    'direct' stores only the diagonal in addition to RI factors and
    occupied intermediates. 'projected' trades memory for faster repeated
    actions and enables backend='gpu'. The latter cache can become large
    when the retained virtual dimensions approach the full space.
    """

    def __init__(self, reference, sector, *, mode='direct', tile=32, backend='cpu'):
        if mode not in ('direct', 'projected'):
            raise ValueError("mode must be 'direct' or 'projected'")
        if mode == 'direct' and backend != 'cpu':
            raise ValueError("use mode='projected' for GPU actions")
        self.mode = mode
        if mode == 'direct':
            self._operators = {'IP': Direct, 'EA': Direct}
        super().__init__(reference, sector, tile=tile, backend=backend)

    def _reference(self, reference, sector):
        if not isinstance(reference, PairReference):
            raise TypeError('use local_eom_pair.from_dlpno on a restricted DLPNO reference')
        self.sector = _sector(sector)
        self.reference = reference
        self.cc = cc = reference.cc
        self.no, self.nv = reference.singles.shape
        self.active_mo = _array(cc.mo_coeff, 'MO coefficients')[:, le._mask(cc)]
        self.e_reference = reference.e_reference
        self.back_transformed = True
        self.gpu = False

    def _check_space(self, space):
        super()._check_space(space)
        if not np.array_equal(space.occupied, self.reference.occupied):
            raise ValueError('pair contractions require the ground occupied frame')

    def _factors(self):
        # The reference already owns the occupied-virtual factors.
        return None

    def _dressed(self, space):
        if self._h is None:
            self._h = PairDressed(self.reference, self.active_mo, self.sector, self.tile)
        return self._h

    def action(self, space, vectors, *, left=False):
        if self.mode == 'projected':
            return super().action(space, vectors, left=left)
        self.prepare(space)
        x = space._rows(vectors, space.size)
        y = self._op.apply(self._dressed(space), space, np.atleast_2d(x), left)
        return y[0] if x.ndim == 1 else y

    def solve(self, space, nroots=1, *, dyson=False, **options):
        """Return expanded EOM roots. For reduced roots use solve_local."""
        if dyson is not False:
            raise ValueError('Dyson orbitals require the separate back_transform Lambda path')
        return super().solve(space, nroots, **options)

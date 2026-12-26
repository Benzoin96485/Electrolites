"""Direct local spin-resolved RI IP/EA-EOM-UCCSD.

Use local_ueom spin spaces with a PySCF or Electrolites DFUCCSD
reference. See docs/M3_LOCAL_UEOM_RI.md for conventions and scope.
"""
from dataclasses import dataclass

import numpy as np

from . import local_ueom
from ._local_ueom_ri_action import EA, IP
from ._local_ueom_ri_factors import Dressed, Factors
from ._local_ueom_ri_residual import assess, image
from ._local_ueom_space import AttachmentSpace, SpinSpace
from .local_eom_ri import LocalRoots as _Roots, _Reduced


@dataclass(frozen=True)
class LocalRoots(_Roots):
    """Roots in a single spin channel with its packed determinant metric."""

    space: SpinSpace | AttachmentSpace


class Problem(_Reduced, local_ueom.Problem):
    """Cache projected spin actions for one fitted UHF or reconstructed reference.

    Select IP or EA when constructing the problem and alpha or beta
    via the space. Host projection handles both spins. The optional GPU
    backend applies the retained operator on device. The tile parameter
    bounds auxiliary batches and IP virtual panels.
    Projected EA accepts ea_cache='auto', 'compact' or 'local' as in
    local_eom_ri.Problem.
    """

    _operators = {'IP': IP, 'EA': EA}
    _roots = LocalRoots
    _full_image = staticmethod(image)
    _assess = staticmethod(assess)

    def _factors(self):
        return Factors(self.cc, self.mo, self.gpu)

    def _dressed(self, space):
        if self._h is None or any(not np.array_equal(x, y)
                                  for x, y in zip(self._h.u, space.occupied)):
            self._h = None
            if self._fit is None:
                self._fit = self._factors()
            self._h = Dressed(self._fit, space.occupied)
        return self._h


def kernel(reference, space, nroots=1, **options):
    """Solve in a spin-selected space and return joint-spin full vectors."""
    return Problem(reference, space.sector).solve(space, nroots, **options)

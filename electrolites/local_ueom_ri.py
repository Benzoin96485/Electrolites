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
from ._local_ueom_space import AttachmentSpace, SpinSpace, _pack, _unpack
from .local_eom import _unit
from .local_eom_ri import LocalRoots as _Roots, _Reduced


@dataclass(frozen=True)
class LocalRoots(_Roots):
    """Roots in a single spin channel with its packed determinant metric."""

    space: SpinSpace | AttachmentSpace

    def _local_score(self, other):
        a, b = self.space, other.space
        if any(not np.allclose(u, v, rtol=0., atol=1e-12)
               for u, v in zip(a.occupied, b.occupied)):
            raise ValueError('tracking reduced roots requires the same occupied rotations')
        n = a._offset[0]
        scores = []
        for x, y in ((self.right, other.right), (self.left, other.left)):
            u, v = _unit(x), _unit(y)
            z = u[:, :n] @ v[:, :n].T
            for i, (p, q) in enumerate(zip(a.blocks, b.blocks)):
                r = u[:, a._offset[i]:a._offset[i+1]]
                s = v[:, b._offset[i]:b._offset[i+1]]
                if not (r.size and s.size):
                    continue
                if a.sector == 'IP':
                    projected = r @ (p.T @ q)
                else:
                    f = p[0].T @ q[0]
                    if len(p) == 1:
                        projected = _pack(f.T @ _unpack(r, len(f)) @ f)
                    else:
                        g = p[1].T @ q[1]
                        w = f.T @ r.reshape(len(r), len(f), len(g)) @ g
                        projected = w.reshape(len(r), -1)
                z += projected @ s.T
            scores.append(z)
        return np.sqrt(abs(scores[0]*scores[1]))


class Problem(_Reduced, local_ueom.Problem):
    """Cache projected spin actions for one fitted UHF or reconstructed reference.

    Select IP or EA when constructing the problem and alpha or beta
    via the space. Host projection handles both spins. The optional GPU
    backend applies the retained operator on device. The tile parameter
    bounds auxiliary batches and IP virtual panels.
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

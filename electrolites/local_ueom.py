"""Local spin-resolved IP-EOM-UCCSD with paired left and right roots.

See docs/M3_LOCAL_EOM.md. The one-hole part is complete for the selected
spin. Each ordered mixed-spin hole pair and each unique same-spin pair
uses its spectator-spin PNOs.
"""
import numpy as np
from scipy.linalg import block_diag
from pyscf.cc import eom_uccsd

from . import _ueom_left
from ._local_eom_space import _array
from ._local_ueom_pno import BackTransformed, back_transform
from ._local_ueom_space import SpinSpace, _dimensions, full_space, pno_space
from .local_eom import Problem as _Problem, track
from .ueom_dyson import _one_spin, _orbitals


__all__ = ['SpinSpace', 'BackTransformed', 'back_transform', 'full_space',
           'pno_space', 'Problem', 'kernel', 'track']


class Problem(_Problem):
    """Share the joint-spin IP intermediates between removal channels."""

    def __init__(self, reference):
        self.sector = 'IP'
        self.back_transformed = isinstance(reference, BackTransformed)
        self.cc = cc = reference.cc if self.back_transformed else reference
        if not self.back_transformed and not getattr(cc, 'converged', False):
            raise RuntimeError('converge the UCCSD reference before IP')
        self.no, self.nv = _dimensions(cc)
        if any(x.dtype.kind != 'f' for x in (*cc.t1, *cc.t2)):
            raise ValueError('real unrestricted amplitudes required')
        masks = cc.get_frozen_mask()
        mo = []
        for occ, c, mask, n, v in zip(cc.mo_occ, cc.mo_coeff, masks, self.no, self.nv):
            if not np.array_equal(_array(occ, 'occupations')[mask], np.repeat([1., 0.], [n, v])):
                raise ValueError('expected real active occupied then virtual MOs in each spin')
            mo.append(_array(c, 'MO coefficients')[:, mask])
        self.active_mo = block_diag(*mo)
        self.e_reference = float(reference.e_reference if self.back_transformed else cc.e_tot)
        self.gpu = hasattr(cc, '_gscf')
        self.eom = eom = cc.EOMIP() if self.gpu else eom_uccsd.EOMIP(cc)
        eom.partition = None
        h = eom.make_imds()
        self._right, self._diag = eom.gen_matvec(h)
        if self.gpu:
            self._left, _ = eom.gen_matvec(h, left=True)
        else:
            def left(xs):
                return [_ueom_left.ip(eom, x, h, np.einsum) for x in xs]
            self._left = left

    def _properties(self, energies, right, left):
        cc = self.cc
        rows = []
        for x, y in zip(left, right):
            lx, ry = [eom_uccsd.vector_to_amplitudes_ip(z, cc.nmo, cc.nocc) for z in (x, y)]
            rows.append([_one_spin('IP', s, cc.t1, cc.t2, cc.l1, cc.l2, lx, ry,
                                   np.einsum, np.concatenate) for s in (0, 1)])
        return _orbitals(cc, 'IP', energies, right, left, rows)


def kernel(reference, space, nroots=1, **kwargs):
    """Convenience entry point for a single spin-removal calculation."""
    return Problem(reference).solve(space, nroots, **kwargs)

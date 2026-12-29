"""Local spin-resolved IP/EA-EOM-UCCSD with paired left and right roots.

See docs/M3_LOCAL_EOM.md. The one-hole part is complete for the selected
spin. Each ordered mixed-spin hole pair and each unique same-spin pair
uses its spectator-spin PNOs. In EA the complete 1p part couples to
same-spin wedge products and opposite-spin product domains per hole.
"""
import numpy as np
from scipy.linalg import block_diag
from pyscf.cc import eom_uccsd, uccsd

from . import _ueom_left
from ._local_eom_space import _array, _sector
from ._local_ueom_pno import BackTransformed, back_transform
from ._local_ueom_space import AttachmentSpace, SpinSpace, _dimensions, full_space, pno_space
from .local_eom import Problem as _Problem, track
from .ueom_dyson import _one_spin, _orbitals


__all__ = ['SpinSpace', 'AttachmentSpace', 'BackTransformed', 'back_transform', 'full_space',
           'pno_space', 'Problem', 'kernel', 'track']


class Problem(_Problem):
    """Share the joint-spin IP or EA intermediates between spin channels.

    On the CPU an existing PySCF ERI object over the same active MOs
    may be reused for EOM. Ground Lambda still uses the CC object's own
    integrals. It is the caller's responsibility to keep them consistent.
    """

    def _reference(self, reference, sector):
        self.sector = _sector(sector)
        self.back_transformed = isinstance(reference, BackTransformed)
        self.cc = cc = reference.cc if self.back_transformed else reference
        if not self.back_transformed and not getattr(cc, 'converged', False):
            raise RuntimeError('converge the UCCSD reference before EOM')
        self.no, self.nv = _dimensions(cc)
        if any(x.dtype.kind != 'f' for x in (*cc.t1, *cc.t2)):
            raise ValueError('real unrestricted amplitudes required')
        masks = cc.get_frozen_mask()
        mo = []
        for occ, c, mask, n, v in zip(cc.mo_occ, cc.mo_coeff, masks, self.no, self.nv):
            if not np.array_equal(_array(occ, 'occupations')[mask], np.repeat([1., 0.], [n, v])):
                raise ValueError('expected real active occupied then virtual MOs in each spin')
            mo.append(_array(c, 'MO coefficients')[:, mask])
        self.mo = tuple(mo)
        self.active_mo = block_diag(*mo)
        self.e_reference = float(reference.e_reference if self.back_transformed else cc.e_tot)
        self.gpu = hasattr(cc, '_gscf')

    def __init__(self, reference, sector='IP', *, eris=None):
        self._reference(reference, sector)
        cc = self.cc
        if self.gpu and eris is not None:
            raise ValueError('explicit ERIs are supported only on CPU')
        kind = 'EOM'+self.sector
        self.eom = eom = getattr(cc, kind)() if self.gpu else getattr(eom_uccsd, kind)(cc)
        eom.partition = None
        h = eom.make_imds() if eris is None else eom.make_imds(eris)
        self._right, self._diag = eom.gen_matvec(h)
        if self.gpu:
            self._left, _ = eom.gen_matvec(h, left=True)
        else:
            def left(xs):
                if self.sector == 'EA':
                    return [_ueom_left.ea(eom, x, h, np.einsum, eom_uccsd._add_vvvv_ea,
                                          uccsd.make_tau) for x in xs]
                return [_ueom_left.ip(eom, x, h, np.einsum) for x in xs]
            self._left = left

    def _properties(self, energies, right, left):
        cc = self.cc
        rows = []
        unpack = getattr(eom_uccsd, 'vector_to_amplitudes_'+self.sector.lower())
        for x, y in zip(left, right):
            lx, ry = [unpack(z, cc.nmo, cc.nocc) for z in (x, y)]
            rows.append([_one_spin(self.sector, s, cc.t1, cc.t2, cc.l1, cc.l2, lx, ry,
                                   np.einsum, np.concatenate) for s in (0, 1)])
        return _orbitals(cc, self.sector, energies, right, left, rows)


def kernel(reference, space, nroots=1, **kwargs):
    """Convenience entry point for a spin-resolved IP or EA calculation."""
    return Problem(reference, space.sector).solve(space, nroots, **kwargs)

"""Spin-resolved local IP/EA from QRO and ROHF DLPNO-CCSD pair frames.

Use direct CPU strips for bounded doubles storage, or a retained cache
for repeated actions on CPU or GPU. See docs/M3_LOCAL_UEOM_PAIR.md.
"""
from scipy.linalg import block_diag

from . import local_ueom_ri as ri
from ._local_eom_space import _array
from ._local_ueom_pair_direct import Direct
from ._local_ueom_pair_reference import PairDressed, PairReference, from_dlpno
from .local_eom_pair import _PairBackend


__all__ = ['PairReference', 'Problem', 'from_dlpno']


class Problem(_PairBackend, ri.Problem):
    """Two independent spin channels on a single frozen DLPNO reference.

    Pick 'IP' or 'EA' here and 'alpha' or 'beta' when defining the
    space. mode='direct' uses CPU strips. mode='projected' caches
    the local links and supports backend='gpu'.
    Projected EA accepts ea_cache='auto', 'compact' or 'local' as in
    local_eom_ri.Problem.
    """
    _direct = Direct
    _dressing = PairDressed

    def _orbitals(self, reference):
        if not isinstance(reference, PairReference):
            raise TypeError('use local_ueom_pair.from_dlpno on an open-shell DLPNO reference')
        cc = reference.cc
        self.no, self.nv = zip(*(x.shape for x in reference.singles))
        self.mo = tuple(_array(c, 'MO coefficients')[:, m] for c, m in
                        zip(cc.mo_coeff, cc.get_frozen_mask()))
        self.active_mo = block_diag(*self.mo)

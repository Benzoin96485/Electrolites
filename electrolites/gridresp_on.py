"""Analytic DFT Hessians with the grid response by default.

Not a kernel: a default.  GPU4PySCF 1.8.1 (and PySCF) implement the
derivative of the integration grid in the RKS/UKS Hessian -- the points and
their Becke weights move with their atoms -- behind
``hessobj.grid_response``, which their ``Hessian.__init__`` sets to
``False``.  Without it the Hessian is not the second derivative of the
energy the SCF minimised: it breaks the translational sum rule
sum_B H_AB = 0, by an amount that grows with an atom's core density --
2.9e-3 Eh/bohr^2 on penicillin V (B3LYP/def2-SVP, level-3 grids), 0.24 on
the Br of HOBr, 1.88 on the Br of Mn(CO)5Br, where Mn-C-O bends move by up
to 270 cm-1.  With it, the analytic Hessian equals a finite-difference
Hessian of grid-response gradients to 1e-5 (HOBr) and 3e-5 (a UKS Ni
complex) and the sum rule holds to 1e-9 (`docs/SPIN_CROSSING_PLAN.md`
§0.2 item 7).

This module wraps the two ``Hessian.__init__`` (``hessian.rks`` and
``hessian.uks``; the density-fitted, solvent and QM/MM Hessians inherit
them) so that a new Hessian object starts with ``grid_response = True``.
Setting the attribute afterwards still works either way, and
``ELECTROLITES_GRID_RESPONSE=0`` in the environment keeps GPU4PySCF's
default.  Gradients are left as GPU4PySCF has them (``grad.grid_response``
off): there the term is below geometry-optimisation thresholds (3.7e-5
Eh/bohr on Mn(CO)5Br, a 0.0003 A change in a TightOpt geometry).

Cost: the grid-response path runs GPU4PySCF's
``_get_vxc_deriv1_grid_response`` and ``_get_exc_deriv2_grid_response``
(the latter with ``fastgridresp``) instead of ``fastxchess``'s versions of
the plain terms; `docs/README_gridresp_on.md` has the measurements.
"""
import os

from gpu4pyscf.hessian import rks as hess_rks, uks as hess_uks

#: whether a new RKS/UKS Hessian object starts with the grid response
DEFAULT = os.environ.get('ELECTROLITES_GRID_RESPONSE', '1').strip().lower() \
    not in ('0', 'false', 'no', 'off')


def _wrap(cls):
    init = cls.__init__
    if getattr(init, '_gridresp_on', False):
        return

    def __init__(self, mf, *args, **kwargs):
        init(self, mf, *args, **kwargs)
        self.grid_response = DEFAULT

    __init__._gridresp_on = True
    __init__.__wrapped__ = init
    __init__.__doc__ = init.__doc__
    cls.__init__ = __init__


_wrap(hess_rks.Hessian)
_wrap(hess_uks.Hessian)

"""Standalone DLPNO-MP2 on the GPU (roadmap M1, first queue item 4).

The DLPNO-CCSD(T) drivers (``electrolites.dlpno``) already compute a
PNO-based local MP2 energy as their first correlated stage -- the pair
prescreening and the MP2 PNOs come from it.  :class:`DLPNO_MP2` runs only
that stage: localisation, dipole estimates of the distant pairs, the crude
semicanonical prescreening, the MP2 PNOs and the iterative PNO-LMP2, and
returns before the CC PNOs, the CCSD and the triples are built (the drivers
stop at ``stop_after = 'mp2'``).

Energy (``e`` dict, Hartree)::

    corr = lmp2_iter + sc_lmp2 + dipole + pno_trunc (+ singles, open shell)

* ``lmp2_iter``: the iterative PNO-LMP2 energy of the pairs kept;
* ``sc_lmp2``: semicanonical MP2 energy of the pairs dropped at the crude
  prescreening (``|e_ij| < T_CUT_PAIRS_MP2``);
* ``dipole``: dipole-approximation energy of the distant pairs (screened by
  the differential overlap ``T_CUT_DO_IJ`` and the dipole estimate
  ``T_CUT_PRE``);
* ``pno_trunc``: the semicanonical MP2 energy lost at the MP2 PNO cut
  (``T_CUT_PNO_MP2``).

Weak pairs (``T_CUT_PAIRS``) matter only for the CC; every pair that passes
the prescreening is a full LMP2 pair here.

Closed shell (RHF): the RHF energy plus ``corr``, the same quantity as
``e['lmp2']`` of DLPNO-CCSD(T).  The analytic gradient of this energy
exists (``nuc_grad_method()``, level ``'mp2'``; RHF, scalar ECPs allowed, no X2C or solvent).

Open shell (high-spin ROHF, or a UHF through its quasi-restricted orbitals):
the local doubles are those of the open-shell DLPNO (spin-orbital PNO-LMP2
on the ROHF/QRO determinant) -- doubles only, with the occupied-virtual
Fock coupling of the non-Brillouin reference left out.  The standard
restricted open-shell MP2 (RMP2, Knowles et al. 1991) adds the singles
``sum_sigma sum_ia |f_ia|^2 / (e_i - e_a)`` in semicanonical orbitals;
``singles=True`` (default) adds that term exactly (canonical, O(o v)) as
``e['singles']``.  Total energy = E(ROHF/QRO determinant) + ``corr``.
The dense and local open-shell adjoints include the chosen singles correction.

    from electrolites.dlpno_mp2 import DLPNO_MP2
    e = DLPNO_MP2(mf, pno='tight').kernel()
"""
import numpy as np

from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

__all__ = ['DLPNO_MP2', 'rohf_singles']


def rohf_singles(C, nd, ns, Fa, Fb, ncore=0):
    """Semicanonical singles energy of a high-spin ROHF/QRO determinant:
    ``sum_sigma sum_ia |f_ia|^2 / (e_i - e_a)`` with each spin's active
    occupied (``ncore`` frozen) and virtual blocks diagonalised separately.
    ``C`` holds doubly, singly, then unoccupied orbitals; ``Fa``/``Fb`` are
    the AO Fock matrices of the determinant."""
    C = np.asarray(C)
    e = 0.
    for F, nocc in ((np.asarray(Fa), nd + ns), (np.asarray(Fb), nd)):
        co, cv = C[:, ncore:nocc], C[:, nocc:]
        eo, uo = np.linalg.eigh(co.T @ F @ co)
        ev, uv = np.linalg.eigh(cv.T @ F @ cv)
        fov = uo.T @ (co.T @ F @ cv) @ uv
        e += float((fov**2 / (eo[:, None] - ev[None, :])).sum())
    return e


class DLPNO_MP2(DLPNO_CCSD_T):
    """DLPNO-MP2 energy and gradient without CCSD or triples.

    Arguments as :class:`electrolites.dlpno_ccsd_t.DLPNO_CCSD_T` (``pno``
    preset ``'loose' | 'normal' | 'tight' | 'very_tight'``, ``auxbasis``,
    ``frozen_core``, threshold overrides such as ``T_CUT_PNO_MP2=1e-10``),
    plus ``singles`` for open shells (see the module docstring).
    ``fragments`` and ``pair_levels`` apply to RHF and ROHF/QRO doubles.
    The pair level ``'hf'`` excludes an RHF pair, including its dipolar tail.
    Open-shell singles remain global. The open-shell adjoint supports
    fragment gradients, including the requested singles correction.
    Closed-shell fragment gradients are available via direct response
    or a local adjoint. The dense RHF energy also supports second
    derivatives with fixed pair selections. See dlpno_field for
    fragment-resolved Hessians and infrared tensors.

    For standalone RHF fragment energies and gradients,
    ``mp2_convention='gross_unordered'`` uses signed gross Mulliken
    fitting populations and unordered spin-summed PNO occupations.
    See docs/DLPNO_FRAGMENT_GRADIENT.md for its separate presets.
    """

    _standalone_mp2 = True

    def __init__(self, mf, pno='normal', auxbasis=None, frozen_core=True,
                 singles=True, *, mp2_convention='default', **kw):
        if mp2_convention not in ('default', 'gross_unordered'):
            raise ValueError("mp2_convention must be 'default' or 'gross_unordered'")
        if mp2_convention == 'gross_unordered':
            if kw.get('fragments') is None:
                raise ValueError('gross_unordered requires fragments')
            if mf.mol.spin or getattr(mf.mo_occ, 'ndim', 0) == 2:
                raise NotImplementedError('gross_unordered requires standalone RHF fragment MP2')
            kw['mp2_convention'] = mp2_convention
        if kw.get('led'):
            raise NotImplementedError('LED requires DLPNO-CCSD or DLPNO-CCSD(T)')
        kw.pop('triples', None)
        super().__init__(mf, pno=pno, triples=None, auxbasis=auxbasis,
                         frozen_core=frozen_core, **kw)
        self.singles = singles

    def build_solver(self):
        s = super().build_solver()
        s.stop_after = 'mp2'
        return s

    @property
    def open_shell(self):
        return hasattr(self.solver, 'e_ref')

    def kernel(self):
        self.e, self.fragment_energies, self.solver = {}, None, None
        self.solver = s = self.build_solver()
        s.kernel()
        self.e = e = dict(s.e)
        if self.open_shell and self.singles:
            e['singles'] = rohf_singles(s.C_ref, s.nd_all, s.ns, s.Fa_ao,
                                        s.Fb_ao, s.ncore)
            e['corr'] = e['lmp2'] + e['singles']
            e['tot'] = s.e_ref + e['corr']
        self._collect_fragments()
        return self.e_tot

    run = kernel

    def nuc_grad_method(self, method='auto', level='mp2', **kwargs):
        if level != 'mp2':
            raise ValueError('DLPNO_MP2 gradients are at level "mp2"')
        return super().nuc_grad_method(method=method, level='mp2', **kwargs)

    Gradients = nuc_grad_method

    def hessian(self, *, backend='numpy', energy_tolerance=2.e-8):
        """Analytic RHF MP2 energy Hessian in Eh/bohr², shape (natm, natm, 3, 3)."""
        from .dlpno_field import nuclear_hessian
        z = nuclear_hessian(self, backend=backend, energy_tolerance=energy_tolerance)
        n = self.mf.mol.natm
        return z.total.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)

    def polarizability(self, *, backend='numpy', energy_tolerance=2.e-8):
        """Analytic static electric dipole polarizability of standalone RHF MP2 (a.u.)."""
        from .dlpno_field import hessian
        return -hessian(self, backend=backend, energy_tolerance=energy_tolerance).total


def _dlpno_mp2(self, pno='normal', **kw):
    return DLPNO_MP2(self, pno=pno, **kw)


def _install():
    from gpu4pyscf.scf import hf
    from electrolites.features import attach
    cur = getattr(hf.SCF, 'DLPNO_MP2', None)
    if not str(getattr(cur, '__module__', '')).startswith('electrolites'):
        attach(hf.SCF, 'DLPNO_MP2', _dlpno_mp2)


_install()

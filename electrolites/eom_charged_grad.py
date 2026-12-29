"""Analytic IP/EA-EOM-CCSD gradients for molecular HF references.

See docs/M3_EOM_CHARGED_GRAD.md for conventions and verification.
"""

from copy import copy
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import gto, lib

from . import _charged_roots as roots
from ._charged_tracking import ChargedTracker
from .eom_tracking import Selection


@dataclass(frozen=True)
class Result:
    """Energy and gradient of one N-1 or N+1 state in Eh and Eh/Bohr.

    omega = E(charged) - E(reference), hence minus the electron affinity
    in the EA sector. relative_gradient has the same convention. dm1 is
    the total relaxed MO density, spin summed for RHF or a spin pair.
    Reference gradient and density are omitted with relative=False.
    density_error is the signed reconstruction error of E_corr + omega.
    gap is the nearest separation in the computed sector, in Eh.
    """

    sector: str
    spin: str | None
    index: int
    energy: float
    omega: float
    gradient: np.ndarray
    dm1: np.ndarray | tuple
    reference_gradient: np.ndarray | None
    reference_dm1: np.ndarray | tuple | None
    selection: Selection | None
    density_error: float
    right_residual: float
    left_residual: float
    gap: float

    @property
    def reference_energy(self):
        return self.energy - self.omega

    @property
    def relative_gradient(self):
        if self.reference_gradient is not None:
            return self.gradient - self.reference_gradient

    @property
    def difference_dm1(self):
        if self.reference_dm1 is not None:
            if isinstance(self.dm1, tuple):
                return tuple(a - b for a, b in zip(self.dm1, self.reference_dm1))
            return self.dm1 - self.reference_dm1


def _options(sector, index, nroots, spin, tracker, conv_tol, z_tol, relative, *,
             sectors=('IP', 'EA'), tracker_type=ChargedTracker):
    if not isinstance(sector, str) or sector.upper() not in sectors:
        raise ValueError(f'sector must be one of {sectors}')
    if spin not in (None, 'alpha', 'beta'):
        raise ValueError("spin must be None, 'alpha' or 'beta'")
    if not isinstance(relative, (bool, np.bool_)):
        raise ValueError('relative must be a boolean')
    if tracker is not None:
        if not isinstance(tracker, tracker_type) or index is not None or nroots is None:
            raise ValueError(f'specify a {tracker_type.__name__} and nroots without an index')
        index = tracker.index
    if index is None:
        index = 0
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ValueError('index must be a nonnegative integer')
    if nroots is None:
        nroots = index + 1
    if isinstance(nroots, bool) or not isinstance(nroots, Integral) or nroots <= index:
        raise ValueError('nroots must cover the selected index')
    if not all(
        isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x) and x > 0
        for x in (conv_tol, z_tol)
    ):
        raise ValueError('conv_tol and z_tol must be positive and finite')
    return sector.upper(), int(index), int(nroots)


def _host_reference(cc):
    from pyscf.cc import ccsd, dfccsd, dfuccsd, uccsd

    if type(cc) not in (ccsd.CCSD, dfccsd.RCCSD, uccsd.UCCSD, dfuccsd.UCCSD):
        raise TypeError('use Electrolites DFCCSD/DFUCCSD or real PySCF CCSD/UCCSD')
    u = isinstance(cc, uccsd.UCCSD)
    mf = cc._scf
    if not cc.converged or not mf.converged:
        raise RuntimeError('converge the HF and CCSD references first')
    if (
        any(mf.istype(t) for t in ('ROHF', 'GHF', 'KohnShamDFT'))
        or not mf.istype('UHF' if u else 'RHF')
        or hasattr(cc.mol, 'lattice_vectors')
        or getattr(mf, 'with_solvent', None) is not None
        or cc.cc2
    ):
        raise NotImplementedError(
            'host EOM gradients require molecular HF and CCSD in vacuum'
        )
    if cc.frozen is not None and (
        isinstance(cc.frozen, bool) or not isinstance(cc.frozen, Integral) or cc.frozen < 0
    ):
        raise NotImplementedError('host gradients require an integer frozen-core count')
    if not (np.array_equal(cc.mo_coeff, mf.mo_coeff) and np.array_equal(cc.mo_occ, mf.mo_occ)):
        raise NotImplementedError('use the canonical HF orbitals and occupations')
    fock = mf.get_fock(dm=mf.make_rdm1())
    data = zip(cc.mo_coeff, mf.mo_energy, fock) if u else [(cc.mo_coeff, mf.mo_energy, fock)]
    for c, eps, f in data:
        if not np.allclose(c.T @ f @ c, np.diag(eps), atol=5e-6, rtol=0):
            raise NotImplementedError('converge HF in canonical orbitals, use DFUCCSD for ROHF')
    mc = copy(cc)
    # The CC multipliers must be independent of the user's DIIS history.
    mc.diis, mc.diis_file = bool(cc.diis), None
    return mc, u


def _reference(cc):
    gpu = hasattr(cc, '_gscf')
    if gpu:
        from .eom_grad import _reference as device_reference

        mc, u = device_reference(cc)
        if u and mc._eris is not None:
            # grad_elec releases its ERI cache. Keep the caller's cache intact.
            mc._eris = copy(mc._eris)
            mc._eris._cache = {}
    else:
        mc, u = _host_reference(cc)
    if not all(
        np.isrealobj(x) and np.isfinite(x).all()
        for x in ((*mc.t1, *mc.t2) if u else (mc.t1, mc.t2))
    ):
        raise ValueError('EOM requires finite real amplitudes')
    if not np.isrealobj(mc.mo_coeff) or not np.isfinite(mc.mo_coeff).all():
        raise NotImplementedError('EOM requires real HF orbitals')
    if any(min(x.shape) == 0 for x in (mc.t1 if u else (mc.t1,))):
        raise NotImplementedError('each spin needs active occupied and virtual orbitals')
    for o in mc.mo_occ if u else (mc.mo_occ,):
        if not np.isin(o, (0.0, 1.0 if u else 2.0)).all() or (np.diff(o) > 0).any():
            raise NotImplementedError('use integer occupations with occupied orbitals first')
    if not gpu:
        # The host RDM construction holds explicit four-index arrays.
        size = max(mc.nmo) if u else mc.nmo
        mb = 8.0e-6 * ((13 if u else 6) * (size + 1) ** 4 + (3 if u else 1) * mc.mol.nao**4)
        if mb > mc.max_memory:
            raise MemoryError(
                f'host EOM response needs about {mb:.0f} MB, '
                'increase max_memory or use DFCCSD/DFUCCSD on GPU'
            )
    mc.l1, mc.l2 = None, None
    mc.conv_tol_normt = min(cc.conv_tol_normt, 1e-10)
    return mc, u, gpu


def kernel(
    cc,
    sector='IP',
    index=None,
    *,
    spin=None,
    nroots=None,
    tracker=None,
    conv_tol=1e-12,
    z_tol=1e-9,
    relative=True,
):
    """Compute the analytic gradient and relaxed density of one isolated root.

    Supply a converged DFCCSD/DFUCCSD or a PySCF CCSD/UCCSD. Roots are
    zero based, ordered by increasing omega within the requested spin.
    For UHF, spin selects the removed (IP) or attached (EA) electron.
    Without a spin filter the sectors are combined. Set relative=False
    to skip the separate reference response. For tracking, set
    tracker=ChargedTracker(index) and an explicit nroots instead of index.
    """
    sector, index, nroots = _options(
        sector, index, nroots, spin, tracker, conv_tol, z_tol, relative
    )
    mc, u, gpu = _reference(cc)
    if gpu:
        from . import _charged_device as backend, eom_gpu

        eris = None
        solve = eom_gpu._on_pool(roots.solve)
    else:
        from . import _charged_host as backend

        eris = mc.ao2mo()
        solve = roots.solve
    pairs = solve(mc, u, gpu, sector, spin, nroots, conv_tol, eris)
    selection = None
    if tracker is not None:
        selection, reference = tracker._propose(mc, u, sector, spin, pairs, nroots)
        if not selection.accepted:
            raise RuntimeError('charged EOM tracking rejected the step, check window and geometry')
        index = selection.index
    omega = float(pairs.energy[index])
    gap = float(np.min(abs(np.delete(pairs.energy, index) - omega), initial=np.inf))
    if gap <= 1e-8:
        raise ValueError('the gradient requires an isolated charged EOM root')
    rn, ln = float(pairs.right_residual[index]), float(pairs.left_residual[index])
    right = roots.unpack(mc, u, sector, pairs.right[index])
    left = roots.unpack(mc, u, sector, pairs.left[index])
    del pairs

    de, dm, error, g0, d0 = _responses(
        backend, mc, eris, u, sector, right, left, omega, z_tol, relative
    )
    result = Result(
        sector,
        spin,
        index,
        float(mc.e_tot) + omega,
        omega,
        de,
        dm,
        g0,
        d0,
        selection,
        error,
        rn,
        ln,
        gap,
    )
    if tracker is not None:
        tracker._commit(selection, reference)
    return result


def _responses(backend, mc, eris, u, sector, right, left, omega, z_tol, relative, **kwargs):
    """Apply state-specific terms only to the target, never to its reference."""
    def response(kind, r, dual, w, **terms):
        de, dm, err = backend.response(mc, eris, u, kind, r, dual, w, z_tol, **terms)
        if not (np.isfinite(de).all() and np.isfinite(dm).all() and np.isfinite(err)):
            raise RuntimeError('nonfinite EOM response')
        count = mc.mol.nelectron + {None: 0, 'IP': -1, 'EA': 1, 'EE': 0}[kind]
        if abs(np.trace(dm, axis1=-1, axis2=-2).sum() - count) > 1e-6:
            raise RuntimeError('EOM density has the wrong trace')
        return de, dm, err

    de, dm, error = response(sector, right, left, omega, **kwargs)
    g0, d0 = None, None
    if relative:
        g0, d0, _ = response(None, None, None, 0.0)
    return de, dm, error, g0, d0


class Scanner(lib.GradScanner):
    """PySCF geometry scanner returning a tracked charged energy and gradient.

    The HF object's device determines the CC solver. On the host use
    auxbasis for a correlation fit. On GPU the fit is always enabled.
    scanner.result contains the last accepted Result.
    """

    _sectors = ('IP', 'EA')

    def __init__(
        self,
        mf,
        sector='IP',
        index=0,
        *,
        spin=None,
        nroots=None,
        threshold=0.5,
        frozen=None,
        auxbasis=None,
        conv_tol=1e-12,
        z_tol=1e-9,
        relative=True,
    ):
        self._auto_window = nroots is None
        if nroots is None and isinstance(index, Integral):
            nroots = index + 2
        self.sector, index, self.nroots = _options(
            sector, index, nroots, spin, None, conv_tol, z_tol, relative, sectors=self._sectors
        )
        self.tracker = ChargedTracker(index, threshold=threshold)
        self.spin, self.relative = spin, relative
        self.base, self.mol = mf, mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.frozen, self.auxbasis = frozen, auxbasis
        self.conv_tol, self.z_tol = conv_tol, z_tol
        self.cc_conv_tol, self.cc_conv_tol_normt, self.cc_max_cycle = 1e-11, 1e-9, 160
        self.atmlst, self.result = None, None
        self._converged = False

    @property
    def converged(self):
        return self._converged

    @property
    def e_tot(self):
        return None if self.result is None else self.result.energy

    def __call__(self, mol_or_geom):
        self._converged = False
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom.copy()
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        if mol.nelec != self.mol.nelec or not np.array_equal(
            mol.atom_charges(), self.mol.atom_charges()
        ):
            raise ValueError('keep atoms, charge and spin fixed during a scan')
        mf = copy(self.base)
        if getattr(mf, 'with_df', None) is not None:
            mf.with_df = copy(mf.with_df)
        mf.chkfile = None
        dm0 = None
        if mf.converged and np.array_equal(mol.ao_loc, self.mol.ao_loc):
            dm0 = mf.make_rdm1()
        mf.reset(mol)
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise RuntimeError('HF did not converge at the new geometry')
        if getattr(mf, 'device', 'cpu') == 'gpu':
            from .dfccsd import DFCCSD
            from .dfuccsd import DFUCCSD

            cls = DFUCCSD if mf.istype('UHF') or mf.istype('ROHF') else DFCCSD
            mc = cls(mf, frozen=self.frozen, auxbasis=self.auxbasis)
        else:
            from pyscf import cc

            if mf.istype('ROHF'):
                raise NotImplementedError('ROHF EOM gradients require GPU DFUCCSD')
            mc = cc.CCSD(mf, frozen=self.frozen)
            if self.auxbasis is not None:
                mc = mc.density_fit(auxbasis=self.auxbasis)
        mc.conv_tol, mc.conv_tol_normt = self.cc_conv_tol, self.cc_conv_tol_normt
        mc.max_cycle = self.cc_max_cycle
        mc.kernel()
        result = self._evaluate(mc)
        self.base, self.mol, self.result = mf, mol, result
        self._converged = True
        g = result.gradient
        return result.energy, g if self.atmlst is None else g[self.atmlst]

    def _evaluate(self, mc):
        nroots = self.nroots
        if self._auto_window:
            u = not np.isscalar(mc.nocc)
            nroots = min(nroots, len(roots.indices(mc, u, self.sector, self.spin)))
        return kernel(
            mc,
            self.sector,
            spin=self.spin,
            nroots=nroots,
            tracker=self.tracker,
            conv_tol=self.conv_tol,
            z_tol=self.z_tol,
            relative=self.relative,
        )

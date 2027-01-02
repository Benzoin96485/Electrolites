"""DLPNO-CCSD(T) on the GPU for GPU4PySCF mean fields (GPU4PySCF has none).

    import electrolites
    electrolites.enable('dlpno')
    mf = gpu4pyscf.scf.RHF(mol).density_fit().run()        # or ROHF / UHF
    e = mf.DLPNO_CCSD_T(pno='normal', triples='t1').kernel()

* closed shell (RHF): ``electrolites.dlpno.rhf.DLPNO`` -- the algorithm of
  Psi4 1.11 (Jiang et al., JCP 161, 082502 (2024)): T1-dressed DLPNO-CCSD,
  semicanonical (T0) and iterative (T) (``triples='t0'`` / ``'t1'``);
* high-spin open shell (ROHF, or UHF through its quasi-restricted orbitals):
  ``electrolites.dlpno.uhf.UDLPNO`` -- the same thresholds with one set of
  PNOs per spatial pair (beta virtuals = PNOs + SOMOs), spin-orbital
  T1-dressed CCSD and spin-blocked (T0) / iterative (T).

``pno`` is one of 'loose', 'normal', 'tight', 'very_tight' (Psi4's
presets, ``electrolites.dlpno.options``); any threshold can be overridden
by keyword (``T_CUT_PNO=1e-8``).  ``triples=None`` stops after the CCSD.
Results: ``.e`` (component dictionary), ``.e_tot``, ``.e_corr``.

For RHF and ROHF/QRO energies, pass a zero-based atom partition via ``fragments`` and
overrides such as ``pair_levels={(0, 1): 'tight'}``. The pair keys are
unordered. Unspecified pairs use ``pno``. Triples entirely inside
``no_triples_fragments`` are excluded. After ``kernel()``,
``.fragment_energies`` holds a correlation breakdown in Hartree.
For CCSD with at least two fragments, ``led=True`` also resolves the
reference and strong-pair excitation types in ``.led`` (docs/M2_LED.md).
For RHF, cc_convention='gross_unordered' applies gross atomic populations,
spin-summed PNO occupations and unordered pair screening to the CC driver.
For real doublets, cc_convention='nev_doublet' uses spin-free NEV-PNOs
with a semilocal UMP2 correction and independent singles spaces.

For high-spin ROHF and UHF/QRO, ``.nuc_grad_method().kernel()`` uses
the host adjoint by default. The local high-spin driver uses host
amplitude iterations with optional GPU RI blocks and GPU transpose
products. See docs/DLPNO_OPEN_GRADIENT.md for the supported combinations.

A UHF mean field is checked for internal instabilities first
(``uhf_stability='check'``: a warning when it is not a minimum;
``'follow'``: followed to a minimum, ``self.mf`` replaced; ``None``: no
check).  Several UHF minima can exist: ``electrolites.dlpno.uhf_ref.
lowest_uhf`` tries several starting points.
"""
import numpy as np
from pyscf.lib import logger

from gpu4pyscf.scf import hf

from electrolites.features import attach


class DLPNO_CCSD_T:
    _standalone_mp2 = False

    def __init__(self, mf, pno='normal', triples='t0', auxbasis=None,
                 frozen_core=True, integral_backend='dense', uhf_stability='check',
                 fragments=None, pair_levels=None, no_triples_fragments=None, led=False,
                 led_localizer='boys', *, cc_convention='default', cc_singles_scale=None,
                 nev_somo='paper', **opts):
        if uhf_stability not in ('check', 'follow', None):
            raise ValueError(f"uhf_stability: 'check', 'follow' or None, not {uhf_stability!r}")
        self.uhf_stability = uhf_stability
        self.mf = mf
        self.pno, self.triples, self.auxbasis = pno, triples, auxbasis
        self.frozen_core = frozen_core
        if integral_backend not in ('dense', 'local'):
            raise ValueError("integral_backend must be 'dense' or 'local'")
        self.integral_backend = integral_backend
        if opts.get('hfld_nev') is True:
            if cc_convention != 'default' or cc_singles_scale is not None:
                raise ValueError("hfld_nev is incompatible with CC pair-space overrides")
            from electrolites.hfld_nev import check_somo
            check_somo(nev_somo)
            opts['nev_somo'] = nev_somo
        elif cc_convention == 'nev_doublet':
            if self._standalone_mp2 or integral_backend != 'dense':
                raise NotImplementedError('nev_doublet requires doublet CC with standard RI')
            from electrolites.dlpno.nev_spaces import singles_scale, validate
            from electrolites.hfld_nev import check_somo
            validate(mf, frozen_core)
            check_somo(nev_somo)
            opts.update(cc_convention=cc_convention, cc_singles_scale=singles_scale(cc_singles_scale),
                        nev_somo=nev_somo)
        elif nev_somo != 'paper':
            raise ValueError('nev_somo requires the doublet NEV-PNO model')
        elif cc_singles_scale is not None:
            if cc_convention != 'gross_unordered':
                raise ValueError("cc_singles_scale requires cc_convention='gross_unordered'")
            opts['cc_singles_scale'] = cc_singles_scale
        if cc_convention not in ('default', 'nev_doublet'):
            if cc_convention != 'gross_unordered':
                raise ValueError("cc_convention must be 'default', 'gross_unordered' or 'nev_doublet'")
            if (self._standalone_mp2 or mf.mol.spin
                    or getattr(mf.mo_occ, 'ndim', 0) == 2):
                raise NotImplementedError('cc_convention requires ordinary RHF CC')
            opts['cc_convention'] = cc_convention
        if isinstance(fragments, str):
            if fragments != 'auto':
                raise ValueError("fragments must be an atom partition or 'auto'")
            from electrolites.dlpno.fragments import auto_fragments
            fragments = auto_fragments(mf.mol)
        if any(x is not None for x in (fragments, pair_levels, no_triples_fragments)):
            if integral_backend == 'local' and (led or mf.mol.spin or getattr(mf.mo_occ, 'ndim', 0) == 2):
                raise NotImplementedError('local fragment rules require closed-shell RHF without LED')
            opts.update(fragments=fragments, pair_levels=pair_levels,
                        no_triples_fragments=no_triples_fragments)
        self.opts = opts
        from electrolites.dlpno.led import _check_localizer
        self.led_localizer = _check_localizer(led_localizer)
        if not led and led_localizer != 'boys':
            raise ValueError('led_localizer requires led=True')
        if led and (fragments is None or len(fragments) < 2):
            raise ValueError('LED needs at least two fragments')
        if led:
            self.opts.setdefault('localizer', 'boys_checked')
        self._want_led = led
        self.led = None
        self.fragment_energies = None
        self.solver = None
        self.e = {}

    def _cpu_mf(self):
        mf = self.mf
        return mf.to_cpu() if hasattr(mf, 'to_cpu') else mf

    def _check_uhf(self):
        mf = self.mf
        if not self.uhf_stability or len(getattr(mf.mo_occ, 'shape', ())) != 2:
            return
        if mf.mol.nelec == (mf.mo_occ.shape[1], 0):
            # Every alpha orbital filled and the beta space empty.
            # There is no spin-preserving occupied-virtual rotation
            # and hence no lowest internal Hessian eigenvector.
            from electrolites.dlpno.setup import asnumpy
            occ = asnumpy(mf.mo_occ)
            if np.all(occ[0] == 1) and np.all(occ[1] == 0):
                return
        from electrolites.dlpno import uhf_ref
        if self.uhf_stability == 'follow':
            self.mf = uhf_ref.follow_instabilities(mf)
            return
        e, _ = uhf_ref.uhf_internal(mf)
        mf.uhf_hessian_eig = e
        if e < -1e-5:
            logger.warn(mf, 'DLPNO_CCSD_T: the UHF is not a minimum (lowest orbital Hessian eigenvalue '
                        '%.3e): its QRO reference is not the lowest one.  Pass uhf_stability="follow", '
                        'or use electrolites.dlpno.uhf_ref.lowest_uhf', e)

    def build_solver(self):
        self._check_uhf()
        mf = self._cpu_mf()
        occ = np.asarray(mf.mo_occ)
        kw = dict(pno=self.pno, triples=self.triples, auxbasis=self.auxbasis,
                  frozen_core=self.frozen_core, **self.opts)
        if self.integral_backend == 'local':
            if occ.ndim == 2 or np.any((occ > .5) & (occ < 1.5)):
                from electrolites.dlpno.reference_cpu import CPUUDLPNO
                return CPUUDLPNO(mf, reference='qro' if occ.ndim == 2 else 'rohf',
                                 integral_backend='local', **kw)
            from electrolites.dlpno.local_gpu import LocalGPUDLPNO
            return LocalGPUDLPNO(mf, **kw)
        if occ.ndim == 2:
            from electrolites.dlpno.uhf import UDLPNO
            return UDLPNO(mf, reference='qro', **kw)
        if np.any((occ > .5) & (occ < 1.5)):
            from electrolites.dlpno.uhf import UDLPNO
            return UDLPNO(mf, **kw)
        from electrolites.dlpno.rhf import DLPNO
        return DLPNO(mf, **kw)

    def kernel(self):
        self.e, self.led, self.fragment_energies, self.solver = {}, None, None, None
        if self._want_led:
            from electrolites.dlpno import led
            led._validate(self.mf)
        self.solver = s = self.build_solver()
        if self._want_led:
            s.fragment_plan.led_requested = True
        try:
            s.kernel()
            if self._want_led:
                self.led = led.decompose(s, led_localizer=self.led_localizer)
        finally:
            if self._want_led:
                vars(s.fragment_plan).pop('led_integrals', None)
        self.e = dict(s.e)
        self._collect_fragments()
        return self.e_tot

    def _collect_fragments(self):
        s = self.solver
        if getattr(s, 'fragment_plan', None) is not None and not s.fragment_plan.isolated:
            ref = s.e_ref if hasattr(s, 'e_ref') else s.mf.e_tot
            self.fragment_energies = s.fragment_plan.result(ref, self.e)

    @property
    def e_corr(self):
        return self.e.get('corr')

    @property
    def e_tot(self):
        return self.e.get('tot')

    run = kernel

    def nuc_grad_method(self, method='auto', **kwargs):
        if 'cc_singles_scale' in self.opts:
            raise NotImplementedError('Independent singles PNOs require an energy calculation')
        if self.mf.mol.spin or getattr(self.mf.mo_occ, 'ndim', 0) == 2:
            if 'fragments' in self.opts:
                from electrolites.dlpno.fragment_response import validate_open_level
                validate_open_level(kwargs.get('level', 'auto'), mp2=self._standalone_mp2,
                                    triples=self.triples)
            if method not in ('auto', 'adjoint'):
                raise ValueError('Open-shell DLPNO gradients require the adjoint method')
            from electrolites.dlpno.open_gradient import OpenShellGradients
            return OpenShellGradients(self, **kwargs)
        if ('fragments' in self.opts or 'cc_convention' in self.opts) and not self._standalone_mp2:
            from electrolites.dlpno.fragment_response import restricted_level
            kwargs['level'] = restricted_level(kwargs.get('level', 'auto'), mp2=False,
                                               triples=self.triples)
        if method == 'auto':
            method = 'adjoint' if self.integral_backend == 'local' else 'direct'
        if (method == 'direct' and self.integral_backend == 'local'
                and ('fragments' in self.opts or 'cc_convention' in self.opts)):
            raise ValueError('Local fragment energies require the matching adjoint')
        if method == 'adjoint':
            from electrolites.dlpno.local import LocalGradients
            return LocalGradients(self, **kwargs)
        if method != 'direct':
            raise ValueError("method must be 'auto', 'direct' or 'adjoint'")
        from electrolites.dlpno.gradient import Gradients
        return Gradients(self, **kwargs)

    Gradients = nuc_grad_method


def _dlpno(self, pno='normal', triples='t0', **kw):
    return DLPNO_CCSD_T(self, pno=pno, triples=triples, **kw)


attach(hf.SCF, 'DLPNO_CCSD_T', _dlpno)

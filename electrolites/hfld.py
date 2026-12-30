"""Hartree–Fock plus London dispersion from inter-subsystem DLPNO doubles.

The CC residual is projected in the occupied LMO basis. The intermediate
projected CC energy and the HFLD total are distinct quantities. See
docs/M3_HFLD.md for the model, ORCA comparisons and limitations.
"""
from dataclasses import dataclass
from numbers import Integral
import os

import numpy as np
from gpu4pyscf.scf import hf

from electrolites.dlpno import led as analysis
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.features import attach


@dataclass
class Interaction:
    """Fixed-geometry interaction in hartree, with own-basis subsystem HF energies."""
    isolated: np.ndarray
    hf: float
    dispersion: float

    @property
    def e_int(self):
        return self.hf + self.dispersion


def _qro_energy(mf, *, qro_fock='average'):
    from electrolites.dlpno.ref_uhf import qro

    c, nd, ns = qro(mf, qro_fock=qro_fock)
    dm = np.array([c[:, :n] @ c[:, :n].T for n in (nd+ns, nd)])
    if hasattr(mf.mo_coeff, '__cuda_array_interface__'):
        import cupy
        dm = cupy.asarray(dm)
    return float(mf.energy_tot(dm=dm))


class HFLD:
    """GPU HFLD for a converged RHF, high-spin ROHF or UHF wavefunction.

    Atom lists in ``fragments`` and fragment lists in ``subsystems`` are
    zero-based partitions. By default each connected component is a fragment
    and each fragment is a subsystem. Set ``led=True`` to decompose the HF
    determinant too. With UHF, dispersion always uses the QRO determinant.
    The additive energy uses UHF unless ``reference='qro'`` is requested.
    For a UHF input, qro_fock='spin_blocks' canonicalizes the doubly
    occupied and virtual blocks with F_beta and F_alpha, respectively.
    This affects the frozen core, independently of the additive energy.
    The default ``strong_model='projected'`` retains the ordinary integrals.
    Experimental ``'pair_domain'`` screens CC couplings by the graph of
    strong inter-subsystem pairs. For doublets only, opt into NEV-PNOs
    and semicanonical UMP2 corrections with pair_density='nev_doublet'.
    Then nev_somo='removal' changes the sign of the SOMO Fock element
    in the auxiliary diagonal density. The default is 'paper'.
    The led_localizer argument selects particle
    localization independently of the occupied orbitals. See docs/M3_HFLD.md.
    """

    def __init__(self, mf, fragments='auto', *, subsystems=None, reference='scf',
                 qro_fock='average', led=False, pno=None, strong_model='projected',
                 led_localizer='boys', pair_density='default', nev_somo='paper', **opts):
        from electrolites.dlpno.ref_uhf import _check_qro_fock

        _check_qro_fock(qro_fock)
        self.qro_fock = qro_fock
        if qro_fock == 'spin_blocks':
            if getattr(mf.mo_occ, 'ndim', 1) != 2:
                raise ValueError("qro_fock='spin_blocks' requires a UHF wavefunction")
            opts['qro_fock'] = qro_fock
        if strong_model not in ('projected', 'pair_domain'):
            raise ValueError("strong_model must be 'projected' or 'pair_domain'")
        if 'hfld_nev' in opts:
            raise ValueError("Use pair_density='nev_doublet' to select NEV-PNOs")
        if opts.get('cc_convention', 'default') != 'default' or opts.get('cc_singles_scale') is not None:
            raise ValueError('HFLD uses pair_density and T_CUT_PNO_DIAG_SCALE for its pair spaces')
        if not isinstance(pair_density, str) or pair_density not in ('default', 'nev_doublet'):
            raise ValueError("pair_density must be 'default' or 'nev_doublet'")
        if pair_density == 'nev_doublet':
            from electrolites.hfld_nev import check_somo, validate_reference

            if strong_model != 'pair_domain':
                raise ValueError("nev_doublet requires strong_model='pair_domain'")
            validate_reference(mf, opts.get('frozen_core', True))
            check_somo(nev_somo)
            opts.update(hfld_nev=True, nev_somo=nev_somo)
        elif nev_somo != 'paper':
            raise ValueError("nev_somo requires pair_density='nev_doublet'")
        self.nev_somo = nev_somo
        self.pair_density = pair_density
        self.strong_model = strong_model
        self.led_localizer = analysis._check_localizer(led_localizer)
        if reference not in ('scf', 'qro'):
            raise ValueError("reference must be 'scf' or 'qro'")
        if 'triples' in opts or 'no_triples_fragments' in opts:
            raise ValueError('HFLD does not include triples')
        if pno is None:
            pno = 'normal'
            opts.setdefault('T_CUT_PAIRS', 1e-5)
        if strong_model == 'pair_domain':
            opts.setdefault('ORCA_COMPAT', True)
            opts.setdefault('MIN_PNOS', 1)
            if mf.mol.spin or getattr(mf.mo_occ, 'ndim', 1) == 2:
                opts.setdefault('LMP2_MODE', 'iterative')
        opts.setdefault('localizer', 'boys_checked')
        self._cc = DLPNO_CCSD_T(mf, fragments=fragments, pno=pno, triples=None, **opts)
        self.fragments = self._cc.opts.get('fragments')
        if self.fragments is None or len(self.fragments) < 2:
            raise ValueError('HFLD needs at least two fragments. Check the atom partition.')
        self.subsystems = subsystems
        self.reference = reference
        self._want_led = led
        self._reset()

    def _reset(self):
        self.e = {}
        self.solver = self.hf_led = self.excitations = self.weak = self.electrons = None

    def build_solver(self):
        analysis._validate(self._cc.mf)
        if self.reference == 'qro' and self._cc.mf.mo_occ.ndim != 2:
            raise ValueError("reference='qro' requires a UHF wavefunction")
        for key in ('DLPNO_CC_AMP', 'DLPNO_LMP2_AMP', 'DLPNO_CKPT_PNO'):
            if os.environ.get(key):
                raise NotImplementedError(f'{key} checkpoints do not encode the HFLD partition')
        s = self._cc.build_solver()
        s.fragment_plan.restrict_doubles(self.subsystems, strong_model=self.strong_model)
        return s

    def kernel(self):
        self._reset()
        s = self.build_solver()
        plan = s.fragment_plan
        try:
            s.kernel()
            with s.mol.with_common_orig(s.mol.atom_coords().mean(axis=0)):
                dipoles = s.mol.intor_symmetric('int1e_r', comp=3)
            weak = plan.weak_dispersion
            if plan.weak_only:
                excitation = analysis.Excitations({}, np.zeros(plan.nfrag), localizer=self.led_localizer)
                analysis._check(weak.sum(), s.e['lmp2'], 'weak dispersion', 1e-10)
            else:
                excitation = analysis._strong(s, dipoles, led_localizer=self.led_localizer)
                analysis._check(excitation.pairs.sum()+analysis._weak(plan).sum(),
                                s.e['ccsd'], 'projected CCSD')
            if self._want_led:
                hf_led = analysis._reference(s, dipoles)
                electrons = hf_led.electrons
            else:
                hf_led = None
                electrons = analysis._occupied(s, dipoles)[3]
        finally:
            vars(plan).pop('led_integrals', None)
        strong = excitation.dispersion
        excluded = plan.subsystem[:, None] == plan.subsystem
        analysis._check(weak[excluded], 0., 'intra-subsystem weak pairs', 1e-12)
        analysis._check(strong[excluded], 0., 'intra-subsystem dispersion', 1e-12)
        determinant = float(getattr(s, 'e_ref', s.mf.e_tot))
        ref = determinant if self.reference == 'qro' else float(s.mf.e_tot)
        corr = float(strong.sum() + weak.sum())
        self.solver, self.hf_led, self.electrons = s, hf_led, electrons
        self.excitations, self.weak = excitation, weak
        self.e = dict(ref=ref, determinant=determinant, reference_shift=ref-determinant,
                      strong=float(strong.sum()), weak=float(weak.sum()), corr=corr, tot=ref+corr)
        return self.e_tot

    run = kernel

    @property
    def dispersion(self):
        """Upper-triangular London dispersion by fragment pair, in hartree."""
        if self.excitations is not None:
            return self.excitations.dispersion + self.weak

    @property
    def e_corr(self):
        return self.e.get('corr')

    @property
    def e_tot(self):
        return self.e.get('tot')

    def interaction(self, charges):
        """Subtract isolated HF energies, using one integer charge per subsystem.

        Spin follows the high-spin assignment of the complex. For multi-fragment
        subsystems the entire group is solved together, without correlation.
        """
        if self.solver is None:
            raise ValueError('run the HFLD complex first')
        s = self.solver
        plan = s.fragment_plan
        sub = plan.subsystem
        n = int(sub.max())+1
        if len(charges) != n:
            raise ValueError('give one charge per subsystem')
        inputs = []
        for k, q in enumerate(charges):
            atoms = np.flatnonzero(sub[plan.atom_fragment] == k)
            na, nb = self.electrons[sub == k].sum(axis=0)
            expected = int(s.mol.atom_charges()[atoms].sum()-na-nb)
            if isinstance(q, bool) or not isinstance(q, Integral) or q != expected:
                raise ValueError(f'subsystem {k} has assigned charge {expected}, given {q!r}')
            inputs.append((atoms, q, int(na-nb)))
        isolated = np.empty(n)
        for k, (atoms, q, spin) in enumerate(inputs):
            mf = analysis._isolated_scf(s, atoms, q, spin, 1)
            if spin and s.reference == 'qro' and self._cc.uhf_stability == 'follow':
                from electrolites.dlpno.uhf_ref import follow_instabilities
                mf = follow_instabilities(mf)
            isolated[k] = (_qro_energy(mf, qro_fock=s.qro_fock)
                           if spin and self.reference == 'qro' else mf.e_tot)
        return Interaction(isolated, float(self.e['ref']-isolated.sum()), self.e_corr)


def _hfld(self, fragments='auto', **kw):
    return HFLD(self, fragments, **kw)


attach(hf.SCF, 'HFLD', _hfld)

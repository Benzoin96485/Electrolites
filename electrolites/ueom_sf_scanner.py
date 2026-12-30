"""PySCF gradient scanner for one tracked DF-EOM-SF-CCSD root.

The SCF runs on the device of the supplied reference. DFUCCSD, the
paired spin-flip eigensolver and analytic response require CUDA.
See docs/M3_UEOM_SF_SCANNER.md.
"""
from copy import copy, deepcopy
from numbers import Integral, Real

import numpy as np
from pyscf import gto, lib

from . import ueom_sf_density as sf
from ._ueom_sf_left import _slices
from .ueom_sf_tracking import SFTracker

__all__ = ['Scanner']


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _positive(**options):
    for name, value in options.items():
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive')


def _molecule(mol):
    if (not isinstance(mol, gto.MoleBase) or hasattr(mol, 'lattice_vectors')
            or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)):
        raise NotImplementedError('use an all-electron molecule with point nuclei')
    if min(mol.nelec) < 1 or max(mol.nelec) >= mol.nao_nr():
        raise ValueError('each spin needs occupied and virtual orbitals')
    if not np.isfinite(mol.atom_coords()).all():
        raise ValueError('nonfinite molecular coordinates')


def _frozen(value, occupations, rohf):
    if value is None:
        return None
    if _integer(value):
        if not 0 <= value < min(occupations):
            raise ValueError('invalid number of frozen occupied orbitals')
        return int(value)
    if rohf:
        raise ValueError('use a frozen core count for ROHF')
    if (not isinstance(value, (list, tuple, np.ndarray))
            or (isinstance(value, np.ndarray) and value.ndim == 0)):
        raise ValueError('expected occupied frozen MO indices')
    if not len(value):
        return None
    both = (value, value) if _integer(value[0]) else value
    if len(both) != 2:
        raise ValueError('specify frozen indices for both spins')
    for group, n in zip(both, occupations):
        if (not isinstance(group, (list, tuple, np.ndarray)) or np.ndim(group) != 1
                or len(group) >= n or not all(_integer(i) and 0 <= i < n for i in group)
                or len(set(group)) != len(group)):
            raise ValueError('freeze distinct occupied indices leaving each spin active')
    return tuple(tuple(map(int, group)) for group in both)


def _clone(mf):
    trial = copy(mf)
    if getattr(mf, 'with_df', None) is not None:
        trial.with_df = copy(mf.with_df)
        # DF.reset() can keep the previous out-of-core destination.
        if hasattr(trial.with_df, '_cderi_to_save'):
            trial.with_df._cderi_to_save = None
    trial.chkfile = trial.diis_file = None
    return trial


def _correlate(mf, frozen, auxbasis, conv_tol, norm_tol, max_cycle):
    from .dfuccsd import DFUCCSD

    cc = DFUCCSD(mf, frozen=frozen, auxbasis=auxbasis)
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = conv_tol, norm_tol, max_cycle
    cc.kernel()
    if not cc.converged or not np.isfinite(cc.e_tot):
        raise RuntimeError('DFUCCSD did not converge at the trial geometry')
    return cc


def _response(cc, p, index, z_tol, gap_tol):
    from .ueom_sf_grad import from_pairs
    return from_pairs(cc, p, index, z_tol=z_tol, gap_tol=gap_tol)


class Scanner(lib.GradScanner):
    """Track an isolated, fixed-polarization DF-EOM-SF-CCSD state.

    Call with a Mole or coordinates in the current molecule's units.
    The return value is (total energy in hartree, gradient in Eh/Bohr).
    After a successful step, result holds the analytic gradient Result
    and selection holds the tracker Selection. Failed calls leave both
    and the accepted HF guess unchanged, with converged=False.
    """

    def __init__(self, mf, index=0, *, delta_ms=-1, nroots=None, threshold=.5,
                 frozen=None, auxbasis=None, conv_tol=1.e-12, z_tol=1.e-9, gap_tol=1.e-7):
        self.tracker = SFTracker(index, threshold=threshold)
        if not _integer(delta_ms) or delta_ms not in (-1, 1):
            raise ValueError('delta_ms must be -1 or +1')
        if nroots is not None and (not _integer(nroots) or nroots <= index):
            raise ValueError('nroots must cover the zero-based index')
        _positive(conv_tol=conv_tol, z_tol=z_tol, gap_tol=gap_tol)
        if (not hasattr(mf, 'istype') or mf.istype('KohnShamDFT')
                or not (mf.istype('UHF') or mf.istype('ROHF'))
                or getattr(mf, 'device', 'cpu') not in ('cpu', 'gpu')):
            raise TypeError('use PySCF or GPU4PySCF UHF or high-spin ROHF')
        if (any(getattr(mf, name, None) is not None
                for name in ('with_solvent', 'with_x2c', 'mm_mol'))
                or getattr(mf, 'only_dfj', False) or hasattr(mf, 'field_components')
                or getattr(mf, 'disp', None)):
            raise NotImplementedError('use nonrelativistic molecular HF in vacuum')
        if isinstance(getattr(mf, 'diis', None), lib.diis.DIIS):
            raise NotImplementedError('use a fresh DIIS history per SCF step')
        _molecule(mf.mol)
        if mf.istype('ROHF') and mf.mol.spin < 0:
            raise ValueError('ROHF requires the high-spin reference with positive spin')
        self.frozen = _frozen(frozen, mf.mol.nelec, mf.istype('ROHF'))
        self.auxbasis = deepcopy(auxbasis)
        self.delta_ms = int(delta_ms)
        self._automatic = nroots is None
        self.nroots = int(index)+2 if self._automatic else int(nroots)
        self.conv_tol, self.z_tol, self.gap_tol = conv_tol, z_tol, gap_tol
        self.cc_conv_tol, self.cc_conv_tol_normt, self.cc_max_cycle = 1.e-12, 1.e-10, 160
        self.base, self.mol = _clone(mf), mf.mol.copy()
        self.base.mol = self.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.atmlst = self.result = self.selection = None
        self._converged = False

    @property
    def converged(self):
        return self._converged

    @property
    def e_tot(self):
        return None if self.result is None else self.result.energy

    def __call__(self, mol_or_geom):
        self._converged = False
        _positive(cc_conv_tol=self.cc_conv_tol, cc_conv_tol_normt=self.cc_conv_tol_normt)
        if not _integer(self.cc_max_cycle) or self.cc_max_cycle < 1:
            raise ValueError('cc_max_cycle must be a positive integer')
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom.copy()
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        _molecule(mol)
        if (mol.nelec != self.mol.nelec or mol.charge != self.mol.charge
                or not np.array_equal(mol.atom_charges(), self.mol.atom_charges())):
            raise ValueError('keep the same atoms, charge and spin during a scan')

        # Reuse the accepted density only on the same AO layout. Both
        # reset() and kernel() mutate their HF and density-fitting objects.
        mf = _clone(self.base)
        dm0 = None
        if mf.converged and np.array_equal(mol.ao_loc, self.mol.ao_loc):
            dm0 = mf.make_rdm1()
        mf.reset(mol)
        mf.kernel(dm0=dm0)
        if not mf.converged or not np.isfinite(mf.e_tot):
            raise RuntimeError('HF did not converge at the trial geometry')
        cc = _correlate(mf, self.frozen, self.auxbasis, self.cc_conv_tol,
                        self.cc_conv_tol_normt, self.cc_max_cycle)
        count = self.nroots
        if self._automatic:
            count = min(count, int(_slices(cc.t1, self.delta_ms)[-1][1].stop))
        densities = sf.kernel(cc, nroots=count, delta_ms=self.delta_ms,
                               conv_tol=self.conv_tol, degeneracy_tol=self.gap_tol)
        with self.tracker.trial(cc, densities) as selected:
            if not selected.accepted:
                raise RuntimeError('spin-flip tracking rejected the step, check the root window')
            result = _response(cc, densities.pairs, selected.index, self.z_tol, self.gap_tol)
            gradient = np.asarray(result.gradient)
            if (result.index != selected.index or result.delta_ms != self.delta_ms
                    or gradient.shape != (mol.natm, 3) or not np.isrealobj(gradient)
                    or not np.isfinite(gradient).all() or not np.isfinite(result.energy)):
                raise RuntimeError('invalid spin-flip energy or gradient')
            output = gradient if self.atmlst is None else gradient[list(self.atmlst)]
            energy, output = float(result.energy), output.copy()

        self.base, self.mol = mf, mol
        self.result, self.selection = result, selected
        self._converged = True
        return energy, output

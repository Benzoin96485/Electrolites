"""Opt-in solute point potentials on a Gaussian molecular LR-C-PCM surface.

Attach to a conventional SCF driver before running it. This module changes
no backend classes or module bindings. See docs/M3_TD_POINT_POTENTIAL.md.
"""
from copy import deepcopy
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
from pyscf import gto, lib
from pyscf.dft.gen_grid import LEBEDEV_ORDER
from pyscf.solvent import pcm

from . import _cpcm_widths
from ._population import array_module, host

__all__ = ['attach', 'scf_gradient']


def _unsupported(self, *args, **kwargs):
    raise NotImplementedError('unsupported point-potential driver, use scf_gradient, '
                              'td_cpcm, utd_cpcm or restricted tda_hessian on the original backend')


def _options(obj):
    if (not isinstance(obj.method, str) or obj.method.upper() not in ('C-PCM', 'CPCM') or
            not isinstance(obj.surface_discretization_method, str) or
            obj.surface_discretization_method.upper() not in ('SWIG', 'ISWIG') or
            obj.frozen or getattr(obj, 'lowmem_intermediate_storage', False) or
            getattr(obj, 'frozen_dm0_for_finite_difference_without_response', None) is not None):
        raise NotImplementedError('point potentials require unfrozen C-PCM with stored surface matrices')
    if (not isinstance(obj.equilibrium_solvation, (bool, np.bool_)) or
            not isinstance(obj.eps, Real) or isinstance(obj.eps, bool) or not obj.eps >= 1 or
            obj.lebedev_order not in LEBEDEV_ORDER or LEBEDEV_ORDER[obj.lebedev_order] not in pcm.XI):
        raise ValueError('invalid dielectric or Lebedev order')
    _cpcm_widths.scale(obj.width_table, LEBEDEV_ORDER[obj.lebedev_order], obj.switch_cutoff)
    if (not isinstance(obj.max_memory, Real) or isinstance(obj.max_memory, bool) or
            not np.isfinite(obj.max_memory) or obj.max_memory <= 0):
        raise ValueError('use a positive finite memory limit')


class _Point:
    """Select Gaussian surface interactions independently of solute integrals."""
    width_table = 'jcp2005'
    switch_cutoff = None
    to_gpu = to_cpu = grad = hess = Hessian = nuc_grad_method = _unsupported

    def reset(self, mol=None):
        super().reset(mol)
        self.v_grids_n = self.e = self.v = self._dm = None
        self._point_revision = None
        return self

    def copy(self):
        obj = super().copy()
        # Equilibrium TD can reuse the factorization. New potentials and
        # charges must never overwrite entries in the SCF result dictionary.
        if self.radii_table is not None:
            obj.radii_table = self.radii_table.copy()
        if self._intermediates:
            self._check_point()
            obj._intermediates = self._intermediates.copy()
            # Surface arrays are linear in the number of points. The
            # dense K factors stay shared until either copy is rebuilt.
            obj.surface = deepcopy(self.surface)
            obj.v_grids_n = self.v_grids_n.copy()
            obj._built_point = obj._configuration()
        return obj

    def build(self, ng=None):
        _options(self)
        n = LEBEDEV_ORDER[self.lebedev_order]
        if ng is not None and ng != n:
            raise ValueError('set lebedev_order on the point-potential object')
        # Bound the dense pair matrices before the backend allocates them.
        # Screening can substantially reduce the actual number of points.
        bound = 8.e-6*16*(self.mol.natm*int(n))**2
        if bound > self.max_memory:
            raise MemoryError(f'unscreened C-PCM workspace {bound:.1f} MB exceeds max_memory')
        if type(self) is not _CPUPoint:
            from . import _tda_gpu
            _tda_gpu.check_memory(bound)
        if self.width_table == 'jcp2005' and self.switch_cutoff is None:
            super().build()
        else:
            _cpcm_widths.build(self, n, type(self) is not _CPUPoint)
        grid = self.surface['grid_coords']
        xp = array_module(grid)
        # Evaluate at the centers, in the same units as the electronic map.
        v = xp.zeros(len(grid))
        for atom, z in zip(self.mol.atom_coords(), self.mol.atom_charges()):
            v += int(z)/xp.linalg.norm(grid-xp.asarray(atom), axis=1)
        if not bool(xp.isfinite(v).all()):
            raise ValueError('singular solute potential on the C-PCM surface')
        self.v_grids_n = v
        self._built_point = self._configuration()
        self._point_revision = object()
        return self

    def _probe_bohr(self):
        # PySCF takes an angstrom probe, GPU4PySCF takes bohr.
        return self.r_probe / lib.param.BOHR if type(self) is _CPUPoint else self.r_probe

    def _configuration(self):
        radii = None
        if self.radii_table is not None:
            raw = host(self.radii_table)
            radii = (raw.dtype.str, raw.shape, raw.tobytes())
        return (self.eps, self.lebedev_order, self.surface_discretization_method.upper(),
                self.vdw_scale, self.r_probe, radii, self.width_table, self.switch_cutoff)

    def _check_point(self):
        _options(self)
        if self._intermediates and (self._built_point != self._configuration() or
                not np.array_equal(host(self.surface['atom_coords']), self.mol.atom_coords())):
            raise ValueError('stale point-potential surface, rebuild and solve again')

    def _get_vind(self, dm):
        self._check_point()
        return super()._get_vind(dm)

    def _B_dot_x(self, dm):
        self._check_point()
        return super()._B_dot_x(dm)


class _CPUPoint(_Point, pcm.PCM):
    _keys = pcm.PCM._keys | {'width_table', 'switch_cutoff'}

    def _blocks(self):
        grid = self.surface['grid_coords']
        # One block of exact point Coulomb integrals. Limit its size even
        # for large max_memory to avoid caching the full AO by grid map.
        budget = min(32., self.max_memory*.1)*1.e6
        size = int(budget//(8*self.mol.nao**2))
        if size < 1:
            raise MemoryError('no space for one AO point-potential matrix')
        for start in range(0, len(grid), size):
            section = slice(start, start+size)
            yield section, self.mol.intor('int1e_grids', grids=grid[section])

    def _get_v(self, dms):
        out = np.empty((len(dms), len(self.v_grids_n)))
        for section, integrals in self._blocks():
            out[:, section] = np.einsum('gij,kij->kg', integrals, dms)
        return out

    def _get_vmat(self, q):
        v = np.zeros((len(q), self.mol.nao, self.mol.nao))
        for section, integrals in self._blocks():
            v -= np.einsum('gij,kg->kij', integrals, q[:, section])
        return v


@lru_cache(maxsize=1)
def _gpu_model():
    # Keep imports optional. Resolve the current grid driver at call time
    # so fastpcmbatch works whether enabled before or after attachment.
    from gpu4pyscf.gto import int3c1e
    from gpu4pyscf.solvent.pcm import PCM

    class _GPUPoint(_Point, PCM):
        _keys = PCM._keys | {'width_table', 'switch_cutoff'}

        def _get_v(self, dms):
            return int3c1e.int1e_grids(self.mol, self.surface['grid_coords'], dm=dms,
                                      charge_exponents=None, intopt=self.intopt)

        def _get_vmat(self, q):
            return -int3c1e.int1e_grids(self.mol, self.surface['grid_coords'], charges=q,
                                       charge_exponents=None, intopt=self.intopt)

    return _GPUPoint


def _is_point(obj):
    return type(obj) is _CPUPoint or (isinstance(obj, _Point) and
                                      not isinstance(obj, pcm.PCM) and type(obj) is _gpu_model())


def _plain(obj, mixin):
    """Remove just our guard before invoking the native undo_solvent."""
    result = lib.view(obj, lib.drop_class(type(obj), mixin)).undo_solvent()
    for key in ('_point_epoch', '_point_model', '_point_solved', '_point_roots', '_point_xc'):
        vars(result).pop(key, None)
    return result


def _copy_grids(obj):
    for key in ('grids', 'nlcgrids', 'cphf_grids', '_numint'):
        component = getattr(obj, key, None)
        if component is not None:
            setattr(obj, key, component.copy())


class _Guard:
    # Native gradient and Hessian drivers read the Gaussian widths in
    # surface directly. A backend conversion can also reconstruct a PCM.
    Gradients = nuc_grad_method = Hessian = nuc_hess_method = nac_method = _unsupported
    to_cpu = to_gpu = as_scanner = PCM = SMD = ddCOSMO = ddPCM = _unsupported

    def copy(self):
        if self.with_solvent is not self._point_model:
            raise ValueError('cannot copy a mismatched point-potential solver')
        obj = super().copy()
        # The copy must not write to the source driver's checkpoint.
        obj.chkfile = None
        vars(obj).pop('_chkfile', None)
        obj._point_model = obj.with_solvent = self.with_solvent.copy()
        if isinstance(self, _PointTD):
            obj._scf = self._scf.copy()
        else:
            obj.scf_summary = self.scf_summary.copy()
            _copy_grids(obj)
        return obj


class _PointTD(_Guard):
    reset = get_ab = _unsupported

    def __setattr__(self, key, value):
        # Both native iterative solvers and explicit X/Y diagonalizations
        # store amplitudes here. Tie each set of roots to its TD field.
        if key == 'xy':
            self._point_roots = None if value is None else self._field_id()
        super().__setattr__(key, value)

    def _field_id(self):
        return (self.with_solvent._point_revision, self.equilibrium_solvation,
                getattr(self, 'singlet', None), repr(getattr(self, 'frozen', None)))

    @property
    def equilibrium_solvation(self):
        return self.with_solvent.equilibrium_solvation

    @equilibrium_solvation.setter
    def equilibrium_solvation(self, value):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError('equilibrium_solvation must be boolean')
        if self.with_solvent is not self._point_model:
            raise ValueError('cannot change a mismatched point-potential solver')
        self.with_solvent.equilibrium_solvation = bool(value)

    def undo_solvent(self):
        obj = _plain(self, _PointTD)
        vars(obj).pop('with_solvent', None)
        obj._scf = self._scf.undo_solvent()
        return obj

    def _check_point_reference(self, *, roots=True):
        mf = self._scf
        if (not isinstance(mf, _PointSCF) or mf._point_epoch is not self._point_epoch
                or not mf.converged or self.mol is not mf.mol):
            raise ValueError('stale point-potential TD reference, create a new TD solver')
        mf._check_solved()
        ground, target = mf.with_solvent, self.with_solvent
        if target is not self._point_model or type(target) is not type(ground) or target.mol is not self.mol:
            raise ValueError('SCF and TD require the same point-potential model')
        target._check_point()
        xp = array_module(ground.v_grids_n)
        if (not target._intermediates or not ground._intermediates or
                target.lebedev_order != ground.lebedev_order or
                target.width_table != ground.width_table or target.switch_cutoff != ground.switch_cutoff or
                target.surface_discretization_method.upper() != ground.surface_discretization_method.upper() or
                any(not xp.array_equal(target.surface[key], ground.surface[key])
                    for key in ('grid_coords', 'charge_exp', 'switch_fun'))):
            raise ValueError('SCF and TD require the same built C-PCM cavity')
        if target.equilibrium_solvation and target.eps != ground.eps:
            raise ValueError('equilibrium TD must use the static dielectric')
        if roots and self.xy is not None and self._point_roots != self._field_id():
            raise ValueError('recompute the TD roots on the current point-potential field')

    def gen_response(self, *args, **kwargs):
        self._check_point_reference(roots=False)
        response = super().gen_response(*args, **kwargs)
        key = self._field_id()

        def apply(dm):
            if (self._scf._point_epoch is not self._point_epoch or
                    self._scf.with_solvent is not self._scf._point_model or
                    self._scf._point_solved is not self._scf.with_solvent._point_revision or
                    self._point_model is not self.with_solvent or self._field_id() != key):
                raise ValueError('rebuild the stale point-potential TD response')
            return response(dm)
        return apply


def _protect_td(td):
    """Cover the native drivers and the full X/Y action in the benchmarks."""
    td._point_epoch = td._scf._point_epoch
    td._point_model = td.with_solvent
    return lib.set_class(td, (_PointTD, type(td)))


class _PointSCF(_Guard):
    density_fit = x2c = x2c1e = newton = stability = _unsupported
    # Unwrapped TD constructors would otherwise use the SCF response,
    # which has no optical field. Use the bound TDA/TDHF/TDDFT methods.
    gen_response = _unsupported
    to_rhf = to_uhf = to_ghf = to_rks = to_uks = to_gks = to_ks = to_hf = _unsupported
    MP2 = DFMP2 = CISD = QCISD = CCSD = CASCI = CASSCF = _unsupported
    TDCIS = dRPA = dTDA = CasidaTDDFT = TDDFTNoHybrid = _unsupported

    def undo_solvent(self):
        return _plain(self, _PointSCF)

    def _check_core(self):
        _conventional(self)

    def _check_molecule(self, mol):
        _molecule(mol)

    def _check_point_reference(self):
        self._check_core()
        obj = self.with_solvent
        if obj is not self._point_model or not _is_point(obj) or obj.mol is not self.mol:
            raise ValueError('point-potential SCF requires its original model and molecule')
        obj._check_point()

    def _check_solved(self):
        self._check_point_reference()
        if (not self.converged or not self.with_solvent._intermediates or
                self._point_solved is not self.with_solvent._point_revision or
                self._point_xc != (getattr(self, 'xc', None), getattr(self, 'omega', None))):
            raise ValueError('solve the point-potential SCF on the current surface')

    def reset(self, mol=None):
        if self.with_solvent is not self._point_model:
            raise ValueError('cannot reset a mismatched point-potential solver')
        if mol is not None:
            self._check_molecule(mol)
        super().reset(mol)
        self._point_epoch = object()
        self._point_solved = None
        self.mo_coeff = self.mo_energy = self.mo_occ = None
        self.converged = False
        self.e_tot = 0.
        return self

    def scf(self, *args, **kwargs):
        from . import _td_response
        self._check_point_reference()
        self._check_molecule(self.mol)
        _td_response._functional(self)
        self.with_solvent.max_memory = self.max_memory
        self._point_epoch = object()
        self._point_solved = None
        result = super().scf(*args, **kwargs)
        if self.converged:
            self._point_solved = self.with_solvent._point_revision
            self._point_xc = getattr(self, 'xc', None), getattr(self, 'omega', None)
        return result

    kernel = scf

    def get_veff(self, *args, **kwargs):
        self._check_point_reference()
        return super().get_veff(*args, **kwargs)

    def _excitation(self, driver, equilibrium_solvation):
        self._check_solved()
        # PySCF's tdscf.TDA/TDHF/TDDFT factories pass their default
        # frozen=None positionally to the bound solvent constructor.
        if equilibrium_solvation is None:
            equilibrium_solvation = False
        if not isinstance(equilibrium_solvation, (bool, np.bool_)):
            raise ValueError('equilibrium_solvation must be boolean')
        td = driver(equilibrium_solvation=equilibrium_solvation)
        return _protect_td(td)

    def TDA(self, equilibrium_solvation=False):
        return self._excitation(super().TDA, equilibrium_solvation)

    def TDHF(self, equilibrium_solvation=False):
        if hasattr(self, 'xc'):
            raise NotImplementedError('use TDDFT on a KS reference')
        return self._excitation(super().TDHF, equilibrium_solvation)

    def TDDFT(self, equilibrium_solvation=False):
        if not hasattr(self, 'xc'):
            raise NotImplementedError('use TDHF on an HF reference')
        return self._excitation(super().TDDFT, equilibrium_solvation)


def _molecule(mol, *, finite=False):
    allowed = (gto.mole.NUC_POINT, gto.mole.NUC_GAUSS) if finite else (gto.mole.NUC_POINT,)
    if (not isinstance(mol, gto.Mole) or hasattr(mol, 'lattice_vectors') or
            mol.cart or mol.symmetry or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or np.any(mol.atom_charges() == 0)
            or not np.isin(mol._atm[:, gto.mole.NUC_MOD_OF], allowed).all()):
        raise NotImplementedError('use an all-electron spherical basis without symmetry' +
                                  ('' if finite else ' and point nuclei'))


def _conventional(mf, *, scalar=False):
    if (getattr(mf, 'with_df', None) is not None
            or (not scalar and getattr(mf, 'with_x2c', None) is not None)
            or getattr(mf, 'disp', None) or getattr(mf, 'mm_mol', None) is not None):
        raise NotImplementedError('use conventional all-electron HF or KS')


def attach(mf, *, eps=80.151, lebedev_order=17, surface_discretization_method='ISWIG',
           width_table='jcp2005', switch_cutoff=None):
    """Return an independent SCF driver with an opt-in C-PCM point potential.

    Supply a conventional RHF, UHF, RKS or UKS driver on the desired
    backend. Rerun SCF before using its TDA, TDHF or TDDFT method.
    For an isolated restricted TDA root, use tda_hessian.analyze on
    the converged TD object for the total energy, gradient and Hessian.
    The default uses the backend's JCP 2005 widths and screening. Set
    width_table='jpcb2005' for the earlier table and switch_cutoff=1.e-7
    to screen on the final switch weight instead of the weighted area.
    """
    _molecule(mf.mol)
    gpu = _vacuum(mf)
    return _wrap(mf, _PointSCF, gpu, eps, lebedev_order, surface_discretization_method,
                 width_table, switch_cutoff)


def _vacuum(mf):
    from pyscf import dft, scf
    from . import _td_response
    if getattr(mf, 'with_solvent', None) is not None:
        raise ValueError('attach to a vacuum SCF driver without a solvent')
    gpu = type(mf).__module__.startswith('gpu4pyscf.')
    if gpu:
        from gpu4pyscf import dft, scf, tdscf  # noqa: F401
    if type(mf) not in (scf.hf.RHF, scf.uhf.UHF, dft.rks.RKS, dft.uks.UKS):
        raise NotImplementedError('point potentials require conventional RHF, UHF, RKS or UKS')
    _conventional(mf)
    _td_response._functional(mf)
    return gpu


def _wrap(mf, mixin, gpu, eps, lebedev_order, surface_discretization_method,
          width_table, switch_cutoff):
    if gpu:
        from gpu4pyscf.solvent import _attach_solvent
    else:
        from pyscf.solvent import _attach_solvent
    if (not isinstance(lebedev_order, Integral) or isinstance(lebedev_order, bool)
            or not isinstance(surface_discretization_method, str)):
        raise ValueError('select a Lebedev order and a cavity discretization')
    model = (_gpu_model() if gpu else _CPUPoint)(mf.mol)
    model.set(eps=eps, lebedev_order=lebedev_order, max_memory=mf.max_memory,
              width_table=width_table, switch_cutoff=switch_cutoff,
              surface_discretization_method=surface_discretization_method.upper())
    _options(model)
    result = _attach_solvent._for_scf(mf, model)
    result._point_model = model
    result.chkfile = None
    vars(result).pop('_chkfile', None)
    _copy_grids(result)
    return lib.set_class(result, (mixin, type(result))).reset()


def _ground_field(mf):
    """Checked ground-state solvent integrals and factorization."""
    from . import _tda_cpcm
    if not isinstance(mf, _PointSCF) or not mf.converged:
        raise ValueError('use a converged point-potential SCF')
    mf._check_solved()
    model = mf.with_solvent
    if type(model) is _CPUPoint:
        pcm_type = pcm.PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM as pcm_type
    f = _tda_cpcm._check(model, mf.mol, pcm_type)
    field = _tda_cpcm.Field(model, f, f, False)
    if field.workspace(False) > mf.max_memory:
        raise MemoryError('estimated surface derivative workspace exceeds max_memory')
    if type(model) is not _CPUPoint:
        from . import _tda_gpu
        _tda_gpu.check_memory(field.workspace(False))
    field.build()
    field.check_ground(mf)
    return field


def scf_gradient(mf, *, grid_response=True):
    """Total ground-state nuclear derivative in Eh/bohr, as a NumPy array."""
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    field = _ground_field(mf)
    d = mf.make_rdm1()
    if d.ndim == 3:
        d = d.sum(axis=0)
    z = array_module(d).zeros_like(d)
    g = mf.undo_solvent().nuc_grad_method()
    if hasattr(mf, 'xc'):
        g.grid_response = grid_response
    return host(g.kernel()) + host(field.first(d, z, z))

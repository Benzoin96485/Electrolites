"""Point solute potentials with a scalar core and equilibrium C-PCM.

The surface interaction is Gaussian. The nuclear and electronic solute
potentials are evaluated at its centers. The reaction potential acts on
the contracted SCF density, outside the scalar transformation.
"""
from copy import copy

from . import td_point_potential as _point
from .scalar_rel import ScalarHelper, _ScalarSCF, scalar_relativistic

__all__ = ['attach', 'scf_gradient']


def _core(mf):
    helper = getattr(mf, 'with_x2c', None)
    if not isinstance(mf, _ScalarSCF) or type(helper) is not ScalarHelper:
        raise NotImplementedError('attach to a scalar_relativistic SCF driver')
    _point._conventional(mf, scalar=True)
    if helper.mol is not mf.mol or helper.external is not None or hasattr(mf, 'field_components'):
        raise ValueError('use the original scalar Hamiltonian without external fields')
    return helper


class _ScalarPoint(_point._PointSCF):
    """Ground state only. Never substitute a Gaussian-solute derivative."""
    TDA = TDHF = TDDFT = _excitation = _point._unsupported
    undo_x2c = _point._unsupported

    def undo_solvent(self):
        return _point._plain(self, _ScalarPoint)

    def _check_core(self):
        _core(self)

    def _check_molecule(self, mol):
        _point._molecule(mol, finite=True)

    def _check_solved(self):
        super()._check_solved()
        h = self.with_x2c
        if (self._scalar_reference != (h.settings(), h._nuclei()) or
                h._built_settings != h.settings() or h._built_nuclei != h._nuclei()):
            raise ValueError('scalar Hamiltonian changed, reset and rerun SCF')

    def copy(self):
        obj = super().copy()
        obj.with_x2c = copy(self.with_x2c)
        return obj


def attach(mf, *, eps=80.151, lebedev_order=17, surface_discretization_method='ISWIG',
           width_table='jcp2005', switch_cutoff=None):
    """Build an independent equilibrium scalar C-PCM SCF on the same backend.

    Start with a conventional vacuum RHF, UHF, RKS or UKS driver wrapped
    by scalar_rel.scalar_relativistic. Converge the returned object before
    calling scf_gradient or the efg_hfc nuclear property derivatives.
    width_table and switch_cutoff follow td_point_potential.attach.
    """
    if getattr(mf, 'with_solvent', None) is not None:
        raise ValueError('attach to a vacuum SCF driver without a solvent')
    helper = _core(mf)
    _point._molecule(mf.mol, finite=True)
    bare = mf.undo_x2c()
    gpu = _point._vacuum(bare)
    scalar = scalar_relativistic(bare, **helper.settings())
    return _point._wrap(scalar, _ScalarPoint, gpu, eps, lebedev_order,
                        surface_discretization_method, width_table, switch_cutoff)


def scf_gradient(mf, *, grid_response=True):
    """Total equilibrium scalar ground-state nuclear derivative in Eh/bohr."""
    if not isinstance(mf, _ScalarPoint):
        raise ValueError('use a scalar point-potential SCF driver')
    return _point.scf_gradient(mf, grid_response=grid_response)

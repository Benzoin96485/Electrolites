"""Local derivatives for neutral single-conformer openCOSMO-RS 24a.

The independent surface variables are coordinates in Å, areas in Å²,
corrected charges in e, cavity volume in Å³ and dielectric energy in Eh.
See docs/M6_COSMORS_GEOMETRY.md for branch checks and conventions.
"""
import numpy as np

from . import _cosmors_geometry, cosmors

__all__ = ['activity_derivatives', 'gsolv_derivatives']


def _neutral(molecules):
    for m in molecules:
        if not isinstance(m, cosmors.Segments):
            raise TypeError('expected one Segments object per neutral molecule')
        # Allow for independent rounding of ORCA charges to nine decimals.
        if abs(m.charge.sum()) > 1.e-7+5.1e-10*len(m.charge):
            raise ValueError('neutral surfaces with corrected screening charges are required')


def _total(result):
    groups = result['term_derivatives'].values()
    result['derivatives'] = tuple({k: sum(v[k] for v in terms) for k in terms[0]}
                                  for terms in zip(*groups))
    for d in result['derivatives']:
        if not all(np.isfinite(v).all() for v in d.values()):
            raise FloatingPointError('nonfinite COSMO-RS surface derivative')
    return result


def activity_derivatives(molecules, x, temperature=cosmors.T0, *, reference='pure', step=.001,
                         combinatorial=True, backend='cpu', max_memory=2048., branch_tol=1.e-12):
    """Log activities and their partials in independent Segments fields.

    As in cosmors.ln_gamma, x includes any zero-concentration probes.
    derivatives[j]['charge'][i] differentiates ln_gamma[i] in all charges
    of component j. The other fields are coords, area, volume and e_diel.
    term_derivatives separates the residual and optional combinatorial terms.
    branch_tol in e/Å² excludes descriptor grid lines, or active H-bond
    thresholds when step=None. max_memory estimates dense response space in MB.
    """
    _neutral(molecules)
    result = _cosmors_geometry.activities(molecules, x, temperature, reference, step, backend,
                                          max_memory, branch_tol)
    if not combinatorial:
        result['term_derivatives'].pop('combinatorial')
        result['combinatorial'] = np.zeros_like(result['residual'])
    result['ln_gamma'] = result['residual']+result['combinatorial']
    return _total(result)


def gsolv_derivatives(solute, solvent, *, molar_volume=None, step=.001, backend='cpu',
                      max_memory=2048., branch_tol=1.e-12):
    """Solvation free energy and partial derivatives at 298.15 K.

    derivatives[0] and derivatives[1] give the solute and solvent partials
    of dgsolv (kJ/mol) in the independent fields of activity_derivatives.
    term_derivatives[name] uses the terms of cosmors.gsolv. A molar_volume
    override and ORCA's measured water volume are held fixed.
    """
    _neutral((solute, solvent))
    return _total(_cosmors_geometry.solvation(solute, solvent, molar_volume, step, backend,
                                               max_memory, branch_tol))

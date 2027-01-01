"""Local derivatives for neutral single-conformer openCOSMO-RS 24a.

The independent surface variables are coordinates in Å, areas in Å²,
corrected charges in e, cavity volume in Å³ and dielectric energy in Eh.
See docs/M6_COSMORS_GEOMETRY.md for branch checks and conventions.
"""
import numpy as np

from . import _cosmors_geometry, cosmors

__all__ = ['activity_derivatives', 'gsolv_derivatives', 'segment_response',
           'activity_geometry', 'gsolv_geometry']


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


def segment_response(mf, *, response_tol=1.e-9, max_cycle=80, level_shift=0., **options):
    """Compute a neutral conductor surface and its first nuclear derivatives.

    Give a gas-phase SCF and the options of cosmors.segments. The result
    contains segments and derivatives[field] with leading axes (atom, xyz),
    in the native Segments units per bohr. response_residual is the maximum
    equilibrium CPHF/CPKS residual in Eh/bohr. The corrected conductor and
    outlying-charge energy gradients are in Eh/bohr. Reuse the result in
    activity_geometry or gsolv_geometry for any number of mixtures.
    """
    from ._cosmors_conductor import response
    return response(mf, response_tol, max_cycle, level_shift, options)


def _surfaces(responses):
    if any(not isinstance(r, dict) or 'segments' not in r or 'derivatives' not in r
           for r in responses):
        raise TypeError('nuclear gradients need segment_response results for every component')
    return [r['segments'] for r in responses]


def _geometry(result, responses):
    leading = np.shape(result.get('ln_gamma', 0.))

    def contract(weights, response):
        jac = response['derivatives']
        n = len(response['segments'].z)
        block = sum(np.reshape(w, (int(np.prod(leading)), -1)) @ jac[k].reshape(3*n, -1).T
                    for k, w in weights.items())
        return block.reshape(leading+(n, 3))

    result['term_gradients'] = {
        name: tuple(contract(d, r) for d, r in zip(group, responses))
        for name, group in result['term_derivatives'].items()}
    result['gradient'] = tuple(sum(terms) for terms in zip(*result['term_gradients'].values()))
    result['margins'] = tuple(dict(m, **r['margins']) for m, r in zip(result['margins'], responses))
    return result


def activity_geometry(responses, x, temperature=cosmors.T0, **options):
    """Nuclear derivatives of all ln_gamma at fixed composition and temperature.

    Pass one segment_response result per species and activity_derivatives
    options. gradient[j][i] has shape (atoms of j, 3) in inverse bohr for
    the response of ln_gamma[i] to the coordinates of molecule j.
    """
    result = activity_derivatives(_surfaces(responses), x, temperature, **options)
    return _geometry(result, responses)


def gsolv_geometry(solute, solvent, **options):
    """Nuclear derivatives of dgsolv at 298.15 K, in kJ/mol/bohr.

    Pass the segment_response results of solute and solvent and any
    gsolv_derivatives options. gradient is a tuple of solute and solvent
    gradients. term_gradients[name] gives the matching pair for each term.
    """
    pair = (solute, solvent)
    return _geometry(gsolv_derivatives(*_surfaces(pair), **options), pair)

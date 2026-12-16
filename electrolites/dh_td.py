"""Global double-hybrid TDA and TDDFT excitation energies on CPU or GPU.

Solve the hybrid RKS and response first, then apply the four spin-resolved
RI doubles terms. See docs/M3_DH_TD.md for conventions and controls.
"""
import numpy as np

from .cis_d import _evaluate
from .dhdft import PARAMETERS

__all__ = ['reference', 'analyze', 'reweight', 'MODELS']

# Only the hybrid parent is shared with the ground-state code. In
# particular the two MP2 spin scales cannot specify four TD scales.
_PARENTS = {name: PARAMETERS[name][0] for name in ('B2PLYP', 'B2GPPLYP', 'PBE0-DH')}
_PARENTS['PBE-QIDH-ORCA7'] = '0.69*HF + 0.31*PBE, 0.67*PBE'

# ORCA 7.0, global double hybrids and §5.7.10. CTss, CTos, CUss, CUos.
_MODELS = {
    'B2PLYP': ('B2PLYP', (.27,)*4),
    'B2GP-PLYP': ('B2GPPLYP', (.36,)*4),
    'PBE0-DH': ('PBE0-DH', (.125,)*4),
    'PBE-QIDH-ORCA7': ('PBE-QIDH-ORCA7', (.33,)*4),
    'SCS/SOS-B2PLYP21': ('B2PLYP', (0., .334, 0., .283)),
    'SCS-B2GP-PLYP21': ('B2GPPLYP', (.018, .475, 0., .468)),
    'SOS-B2GP-PLYP21': ('B2GPPLYP', (0., .489, 0., .484)),
    'SCS-PBE-QIDH': ('PBE-QIDH-ORCA7', (.07, .515, .096, .524)),
    'SOS-PBE-QIDH': ('PBE-QIDH-ORCA7', (0., .547, 0., .573)),
}
MODELS = tuple(_MODELS)


def _model(name):
    name = name.upper()
    if name == 'B2GPPLYP':
        name = 'B2GP-PLYP'
    if name not in _MODELS:
        raise ValueError(f'unknown TD double hybrid {name!r}, choose one of {MODELS}')
    parent, weights = _MODELS[name]
    return name, _PARENTS[parent], np.asarray(weights)


def reference(mol, model, *, gpu=False):
    """Build an unrun conventional RKS object for the specified TD model."""
    from pyscf import dft
    _, xc, _ = _model(model)
    if mol.spin:
        raise NotImplementedError('TD double hybrids require a closed shell')
    mf = dft.RKS(mol, xc=xc)
    return mf.to_gpu() if gpu else mf


def reweight(result, model):
    """Reuse unscaled terms for a model with the identical hybrid parent."""
    name, xc, scale = _model(model)
    if result['parent_xc'] != xc:
        raise ValueError('new model requires a different RKS parent and response solve')
    shift = result['components'] @ scale
    return dict(result, model=name, scaling=scale, correction=shift,
                excitation=result['uncorrected']+shift)


def analyze(td, model, *, auxbasis=None, block_size=4, denom_tol=1e-8, root_tol=1e-6):
    """Correct all converged singlet or triplet roots in input order, in Eh.

    Use reference(mol, model) to construct the RKS parent. Full TDDFT uses
    the response-normalized X+Y projection. There is no additional ground
    state MP2 subtraction. Neither SCF nor TD data are modified.
    """
    name, xc, _ = _model(model)
    mf = td._scf
    if (getattr(mf, 'xc', None) != xc or getattr(mf, 'disp', None)
            or getattr(mf, 'omega', None) or mf.do_nlc()):
        raise ValueError(f'{name} requires the RKS parent built by dh_td.reference')
    result = _evaluate(td, auxbasis, block_size, denom_tol, root_tol, ks=True)
    result['parent_xc'] = xc
    return reweight(result, name)

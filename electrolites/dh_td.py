"""Global and long-range corrected double-hybrid TDA and TDDFT on CPU or GPU.

Solve the hybrid RKS or UKS and response first, then apply the four spin-resolved
RI doubles terms. See docs/M3_DH_TD.md for conventions and controls.
"""
import numpy as np

from ._population import array_module, host
from .cis_d import _evaluate, _unrestricted, solve_frozen, solve_window
from ._doubles_parent import build_parent
from ._doubles_window import _SelectedResponse
from .dhdft import PARAMETERS

__all__ = ['reference', 'analyze', 'reweight', 'solve_frozen', 'solve_window', 'MODELS']

# Only the hybrid parent is shared with the ground-state code. In
# particular the two MP2 spin scales cannot specify four TD scales.
_LC = ('WB2PLYP', 'WB2GP-PLYP', 'RSX-QIDH', 'RSX-0DH', 'WB88PP86', 'WPBEPP86')
_PARENTS = {name: PARAMETERS[name][0] for name in ('B2PLYP', 'B2GPPLYP', 'PBE0-DH', *_LC)}
_PARENTS['PBE-QIDH-ORCA7'] = '0.69*HF + 0.31*PBE, 0.67*PBE'
# ORCA 7 changed the local part of P86 to PZ81. Preserve the ORCA 6
# ground-state parameters in dhdft.
for _name in ('WB88PP86', 'WPBEPP86'):
    _PARENTS[_name] = _PARENTS[_name].replace('GGA_C_P86VWN', 'GGA_C_P86')

# ORCA 7.0, §§3.3 and 5.7.10. CTss, CTos, CUss, CUos.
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
    # Full Coulomb doubles and the Casanova-Paez & Goerigk spin scales.
    'WB2PLYP': ('WB2PLYP', (.27,)*4),
    'WB2GP-PLYP': ('WB2GP-PLYP', (.36,)*4),
    'RSX-QIDH': ('RSX-QIDH', (.33,)*4),
    'RSX-0DH': ('RSX-0DH', (.125,)*4),
    'WB88PP86': ('WB88PP86', (.42,)*4),
    'WPBEPP86': ('WPBEPP86', (.48,)*4),
    'SCS/SOS-WB2PLYP': ('WB2PLYP', (0., .433, 0., .460)),
    'SCS-WB2GP-PLYP': ('WB2GP-PLYP', (0., .571, .135, .558)),
    'SOS-WB2GP-PLYP': ('WB2GP-PLYP', (0., .570, 0., .610)),
    'SCS-RSX-QIDH': ('RSX-QIDH', (.174, .541, .586, .424)),
    'SOS-RSX-QIDH': ('RSX-QIDH', (0., .632, 0., .714)),
    'SCS-WB88PP86': ('WB88PP86', (0., .557, .092, .545)),
    'SOS-WB88PP86': ('WB88PP86', (0., .559, 0., .599)),
    'SCS-WPBEPP86': ('WPBEPP86', (0., .610, .297, .540)),
    'SOS-WPBEPP86': ('WPBEPP86', (0., .613, 0., .669)),
}
MODELS = tuple(_MODELS)


def _model(name, doubles='coulomb'):
    name = name.upper()
    if name == 'B2GPPLYP':
        name = 'B2GP-PLYP'
    if name not in _MODELS:
        raise ValueError(f'unknown TD double hybrid {name!r}, choose one of {MODELS}')
    parent, weights = _MODELS[name]
    if doubles == 'orca7-nori' and name == 'WB2GP-PLYP':
        # ORCA 7.0.0 applies unit scales to the literal keyword only.
        weights = (1.,)*4
    return name, _PARENTS[parent], np.asarray(weights)


def reference(mol, model, *, gpu=False, jfit=None, jkfit=None):
    """Build an unrun RKS parent, or UKS if mol.spin is nonzero.

    Set jfit for RI-J with exact K, or jkfit to fit both J and K. The
    doubles auxiliary basis is independent. For an unrestricted closed
    shell use mf.to_uks() and run its kernel from the converged density.
    """
    from pyscf import dft
    name, xc, _ = _model(model)
    lc = _MODELS[name][0] in _LC
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    return build_parent(mf, gpu=gpu, jfit=jfit, jkfit=jkfit, lc=lc)


def reweight(result, model):
    """Reuse unscaled terms for a model with the identical hybrid parent."""
    if 'ground_scaling' in result:
        raise ValueError('recompute derivatives with dh_td_grad.analyze for new spin factors')
    name, xc, scale = _model(model, result.get('doubles'))
    if result['parent_xc'] != xc:
        raise ValueError('new model requires a different KS parent and response solve')
    shift = result['components'] @ scale
    return dict(result, model=name, scaling=scale, correction=shift,
                excitation=result['uncorrected']+shift)


def analyze(td, model, *, auxbasis=None, block_size=4, denom_tol=1e-8, root_tol=1e-6,
            projection='x+y', doubles='coulomb'):
    """Correct all converged RKS or spin-conserving UKS roots in input order, in Eh.

    Use reference(mol, model, gpu=...) to construct the KS parent.
    Full TDDFT defaults to response-normalized X+Y as measured in ORCA 7.
    Set projection='x' for the forward-only form described by Grimme and
    Neese. TDA gives the same result in both modes. Neither option changes
    the response solution or subtracts another ground-state MP2 energy.

    A solve_window pair_mask restricts X and Y together. The projected
    residual checks both blocks. Doubles still use the full orbital lists.

    Fitted parents require the default full-Coulomb doubles. For conventional
    LC parents doubles='orca7-nori' reproduces the ORCA 7.0.0 NoRI path,
    including mixed three-centre integrals and unit WB2GP-PLYP scaling.
    """
    name, xc, omega, hf, rs = _settings(td, model, projection, doubles)
    evaluate = _unrestricted if host(td._scf.mo_occ).ndim == 2 else _evaluate
    result = evaluate(td, auxbasis, block_size, denom_tol, root_tol, ks=True,
                      projection=projection, rs=rs)
    result.update(projection=projection, doubles=doubles, parent_xc=xc,
                  omega=omega, hf=hf)
    if isinstance(td, _SelectedResponse):
        result.update(occupied=td.occupied, virtual=td.virtual,
                      pair_mask=td.pair_mask, pair_count=td.pair_count)
    return reweight(result, name)


def _settings(td, model, projection, doubles):
    """Check the hybrid parent and select the operator for the RI shift."""
    name, xc, _ = _model(model)
    if projection not in ('x+y', 'x'):
        raise ValueError("projection must be 'x+y' or 'x'")
    lc = _MODELS[name][0] in _LC
    if doubles != 'coulomb' and not (lc and doubles == 'orca7-nori'):
        raise ValueError("use doubles='coulomb' or, for LC models only, 'orca7-nori'")
    mf = td._scf
    if (getattr(mf, 'xc', None) != xc or getattr(mf, 'disp', None)
            or getattr(mf, 'omega', None) or mf.do_nlc()):
        raise ValueError(f'{name} requires the KS parent built by dh_td.reference')
    if getattr(mf, 'with_df', None) is not None and doubles != 'coulomb':
        raise NotImplementedError('RI-J and RI-JK parents require Coulomb doubles')
    omega, long_range, hf = mf._numint.rsh_and_hybrid_coeff(xc)
    if lc and (omega <= 0 or not np.isclose(long_range, 1.)):
        raise ValueError('expected full long-range exchange')
    if lc and array_module(mf.mo_coeff[0]) is not np:
        from .xc_omega import check_device
        check_device(mf._numint, xc, int(host(mf.mo_occ).ndim == 2))
    rs = (omega, hf) if doubles == 'orca7-nori' else None
    return name, xc, omega, hf, rs

"""Resonant inelastic X-ray scattering from ROCIS on a reference CSF with any spin coupling.

Maps, widths and results are those of ``rocis_rixs``.  See docs/M3_ROCIS_GENERAL_RIXS.md.
"""
from functools import partial
from types import SimpleNamespace

from . import gs_rocis, gs_rocis_soc, rocis_rixs

__all__ = ['analyze', 'core_widths', 'spectrum']
core_widths = rocis_rixs.core_widths
spectrum = rocis_rixs.spectrum


def analyze(mf, reference, orbwin, nroots=None, *, soc_scale=0., stationarity_tol=1.e-5,
            **options):
    """Solve one joint ROCIS for (core_lo, core_hi, donor_lo, donor_hi, start, stop).

    ``reference`` is a result of ``csf_rohf.scf`` or a pair (csf, mo_coeff).
    Bounds are inclusive and zero-based in the order closed, CSF, virtual.
    The core donors must be closed.  The second donors may contain CSF
    orbitals, and space='complete' needs all of them as donors and acceptors.

    nroots counts excited roots of the reference spin and must reach the core
    band.  Set soc_scale=1 for spin-orbit coupling, and higher or lower for
    the S+1 and S-1 roots that it mixes.  Other options follow
    ``gs_rocis_soc.analyze``, except resolve_core and core_shell.

    The result has the fields of ``rocis_rixs.analyze`` except mo_energy,
    and is the input of ``spectrum``, ``core_widths`` and
    ``rocis_convergence.rixs``.  Check ``reference_weight`` and
    ``populations`` for the initial levels.
    """
    signs, c, closed = gs_rocis._reference(mf, reference, stationarity_tol)
    ref = SimpleNamespace(mol=mf.mol, mo_coeff=c,
                          mo_occ=gs_rocis_soc._occupation(signs, closed, c.shape[1]))
    solve = partial(gs_rocis_soc.analyze, mf, reference, nroots, stationarity_tol=stationarity_tol)
    return rocis_rixs._joint(ref, orbwin, solve, soc_scale, options)

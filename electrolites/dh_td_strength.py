"""Energy-only oscillator and rotatory strengths for CIS(D) and double hybrids.

Use the original response transition density at both frequencies. See
docs/M3_DH_TD_STRENGTH.md for conventions and executable ORCA comparisons.
"""
import numpy as np

from . import _utd, cis_d, dh_td, ops
from ._population import array_module, host

__all__ = ['analyze']


def _channels(td, result):
    """Use the same orbital order as the checked RI energy, including masked zeros."""
    mf = td._scf
    restricted = result['singlet'] is not None
    xp = array_module(mf.mo_coeff[0])
    coeff = (mf.mo_coeff,) if restricted else mf.mo_coeff
    if result['ncore'] is None:
        occ, vir = result['occupied'], result['virtual']
        if restricted:
            occ, vir = (occ,), (vir,)
    else:
        occupations = np.atleast_2d(host(mf.mo_occ))
        occ = [np.flatnonzero(o > 0)[result['ncore']:] for o in occupations]
        vir = [np.flatnonzero(o == 0) for o in occupations]

    def amplitudes(spin, part):
        return xp.stack([xp.asarray(xy[part] if restricted else xy[part][spin]) for xy in td.xy])

    blocks = []
    for spin, (c, i, a) in enumerate(zip(coeff, occ, vir)):
        x = amplitudes(spin, 0)
        if result['tda']:
            plus = minus = x
        else:
            y = amplitudes(spin, 1)
            plus, minus = x+y, x-y
        blocks.append((c[:, xp.asarray(i)], c[:, xp.asarray(a)], plus, minus))

    # Normalize X+Y jointly for populations only. Restricted PySCF stores
    # one spin with norm 1/2. The two spin-free transition amplitudes
    # cancel for triplets and add with equal sign for singlets.
    norm = xp.sqrt(sum((p*p).sum(axis=(1, 2)) for _, _, p, _ in blocks))
    if not bool(xp.all(xp.isfinite(norm) & (norm > 1.e-12))):
        raise ValueError('invalid X+Y projection')
    channels = []
    for ci, ca, p, m in blocks:
        unit = p/norm[:, None, None]
        if restricted:
            factor = 2. if result['singlet'] else 0.
            p, m = factor*p, factor*m
        channels.append(_utd.Channel(ci, ca, unit, p, m))
    return tuple(channels)


def analyze(td, model=None, *, auxbasis=None, scaling=None, projection='x+y', doubles='coulomb',
            block_size=4, denom_tol=1.e-8, root_tol=1.e-6, origin='mass',
            multipoles=True, semiclassical=False, angular_points=110):
    """Evaluate absorption and ECD at the parent and corrected excitation energies.

    Omit model for RHF/UHF CIS(D), optionally supplying four spin weights
    in CTss, CTos, CUss, CUos order. For a KS TDA or full response pass
    the model used in dh_td.reference. The projection and doubles options
    affect the energy only. Both spectra use X+Y for even and X-Y for odd
    operators, including for projection='x'. There is no correlated
    correction to the transition density or wavefunction.

    Accepts the same orbital selections, spin channels, integral backends
    and fits as cis_d.analyze or dh_td.analyze. The result and its parent
    entry are suitable for ops.spectrum and, with multipoles, also
    ecd.spectrum. Arrays retain input order. energy_order gives one-based
    root indices sorted by energy.
    doubles_result holds the underlying energy analysis and diagnostics.
    With semiclassical=True the finite-wavelength absorption and circular
    difference use the respective photon wave vectors in the two records.
    """
    point = ops._origin(td.mol, origin, multipoles, semiclassical, angular_points)
    options = dict(auxbasis=auxbasis, block_size=block_size, denom_tol=denom_tol, root_tol=root_tol)
    if model is None:
        if hasattr(td._scf, 'xc'):
            raise ValueError('specify the double-hybrid model for a KS response')
        if projection != 'x+y' or doubles != 'coulomb':
            raise ValueError('projection and doubles options require a double-hybrid model')
        if scaling is not None:
            options['scaling'] = scaling
        analysis = cis_d.analyze(td, **options)
        parent = analysis['cis']
    else:
        if scaling is not None:
            raise ValueError('double-hybrid spin weights are fixed by the model')
        analysis = dh_td.analyze(td, model, projection=projection, doubles=doubles, **options)
        parent = analysis['uncorrected']

    energy = np.asarray(analysis['excitation'])
    if not np.all(np.isfinite(energy) & (energy > 0.)):
        raise ValueError('optical strengths require positive finite corrected excitation energies')
    states = _utd.States(_channels(td, analysis), energy.copy(), analysis['tda'],
                         analysis['root_residual'].copy())
    result = ops._sticks(td, states, point, multipoles, semiclassical, angular_points,
                         parent_energy=parent, circular=semiclassical)
    for row in (result, result['parent']):
        row.update(reference=analysis['reference'], singlet=analysis['singlet'],
                   energy_order=np.argsort(row['energy'], kind='stable')+1)
        if multipoles:
            row['e_ev'] = row['energy_ev']  # ecd.spectrum energy convention
    result.update(energy_only=True, correction=analysis['correction'].copy(),
                  doubles_result=analysis)
    return result

"""One-photon absorption and ECD from full EE-ADC(2) ISR transition densities.

Use analyze(adc) after an RHF or UHF valence or CVS-EE solve. Results
are host arrays compatible with ops.spectrum and ecd.spectrum. See
docs/M3_ADC_OPS.md for orientation, grouping and gauge conventions.
"""
import numpy as np
from pyscf.adc import radc

from . import adc_population, ops, uadc_population
from ._population import host
from .ops import spectrum

__all__ = ['analyze', 'polarized', 'spectrum']


def _restricted_metric(es, groups, slices, density, xp):
    """Orthonormalize repeated singlet roots and moments in the same basis.

    Both restricted backends store the full columns on the host. Only
    the small inverse square root is needed by the AO contractions.
    """
    o, v = es._nocc, es._nvir
    if es.U.shape[0] != o*v + (o*v)**2:
        raise ValueError('invalid restricted EE vector layout')
    for group, rows in zip(groups, slices, strict=True):
        u = es.U[:, list(group)]
        d = u[o*v:].reshape(o, o, v, v, len(group))
        # G = I on singles and 1 - P_ab/2 on spatial doubles.
        gram = u.T @ u - .5*np.einsum('ijabk,ijbal->kl', d, d)
        if not np.allclose(gram.diagonal(), 1., rtol=0., atol=1.e-7):
            raise ValueError('expected normalized restricted EE vectors')
        if len(group) == 1:
            continue
        w, q = np.linalg.eigh(.5*(gram+gram.T))
        if w[0] <= 1.e-8*w[-1]:
            raise ValueError('linearly dependent vectors in a degenerate ADC group')
        inverse = (q / np.sqrt(w)) @ q.T
        block = density[rows]
        block[:] = (xp.asarray(inverse) @ block.reshape(len(group), -1)).reshape(block.shape)


def _density(adc, es, xp, restricted, selected):
    """AO rows p, columns q for <0|p^+ q|n>, contracted with O_pq."""
    mol = es.mol
    overlap = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    rho = xp.zeros((len(selected), mol.nao, mol.nao))
    if restricted:
        channels = [(es.mo_coeff, es.X)]
    else:
        if len(es.mo_coeff) != 2 or len(es.X) != 2:
            raise ValueError('expected alpha and beta transition moments')
        channels = zip(es.mo_coeff, es.X, strict=True)
        for c, c0, mask in zip(es.mo_coeff, es.mo_coeff_hf, adc.get_frozen_mask(), strict=True):
            if not bool(xp.array_equal(c, c0[:, mask])):
                raise ValueError('frozen selection changed after the ADC solve')
    for c, x in channels:
        c = xp.asarray(c)
        if (c.dtype.kind != 'f' or c.ndim != 2 or c.shape[0] != mol.nao
                or not bool(xp.allclose(c.T @ overlap @ c, xp.eye(c.shape[1]),
                                        rtol=0., atol=1.e-7))):
            raise ValueError('expected real orthonormal active orbitals')
        if x.shape != (len(es.E), c.shape[1], c.shape[1]):
            raise ValueError('ADC transition moments do not match the active space')
        t = xp.asarray(x[selected])
        if not bool(xp.allclose(xp.trace(t, axis1=1, axis2=2), 0., atol=1.e-8)):
            raise ValueError('nonzero EE transition electron count')
        # ADC X starts with the hole-particle (ov) block. In the
        # population convention this AO matrix is dm_0k.T. Exchanging
        # the indices would reverse both derivative moments.
        rho += c @ t @ c.T
    if restricted:
        rho *= np.sqrt(2.)
    d = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    raw = xp.einsum('npq,xpq->nx', rho, d)
    f = (2./3)*host(es.E)[selected]*host((raw**2).sum(axis=1))
    if not np.allclose(f, host(es.P)[selected], rtol=1.e-7, atol=1.e-8):
        raise ValueError('ADC transition moments disagree with the reported strengths')
    return rho


def _collapse(result, slices):
    """Add intensities, never amplitudes, in a complete spatial group."""
    starts = [s.start for s in slices]
    for key in ('dipole', 'velocity', 'angular_momentum',
                'quadrupole_length', 'quadrupole_velocity'):
        result.pop(key, None)
    for key in ('energy', 'energy_ev', 'adjusted_origin'):
        if key in result:
            result[key] = result[key][starts]
    for key, a in result.items():
        if key.startswith(('f_', 'R_', 'df_')):
            result[key] = np.add.reduceat(a, starts, axis=0)


def analyze(adc, indices=None, *, origin='mass', multipoles=True, semiclassical=False,
            angular_points=110, group_degenerate=False, degeneracy_tol=1.e-8):
    """Analyze positive-energy EE-ADC(2) roots with full transition moments.

    Pass the parent solver. Indices are zero-based, defaulting to all
    computed roots. For a complete repeated eigenvalue select every member
    with group_degenerate=True. This returns summed strengths at the mean
    energy, with a shared adjusted origin and no signed moment arrays.
    The clustering tolerance is in hartree.

    By default include ECD, magnetic dipole, electric quadrupole, adjusted
    and second-order isotropic strengths. Set semiclassical=True for full
    transverse plane-wave absorption and ECD. Origin is 'mass', 'charge' or a point
    in bohr. Rotatory strengths are in a.u. and in 1e-40 cgs (_cgs suffix).
    """
    restricted = isinstance(adc, radc.RADC)
    if restricted:
        xp, es = adc_population._spectrum(adc)
        method = ('CVS-' if hasattr(es, 'cvs_core_orbitals') else '') + 'EE-ADC(2)'
    else:
        xp, es, _, method = uadc_population._backend(adc, allow_ee_df=True)
    if es.method_type != 'ee':
        raise NotImplementedError('absorption requires neutral EE-ADC(2) roots')
    if xp is np:
        if getattr(adc, 'ncvs', None) is not None:
            raise NotImplementedError('use the Electrolites CVS-EE solver for core spectra')
        # PySCF stores a bound integral builder on the excited-state
        # object. The residual must refer to the same fit as the kernel.
        if es.with_df is not adc.with_df:
            raise ValueError('density fitting changed after the ADC solve')
    if not restricted and (es.t2[1] is None or any(t is None for t in es.t2[1])):
        raise ValueError('run with full second-order EE moments')
    mf, mol = adc._scf, es.mol
    if (mol.cart or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or np.any(mol.atom_charges() == 0) or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'with_solvent', None) is not None
            or getattr(adc, 'with_solvent', None) is not None):
        raise NotImplementedError('requires nonrelativistic spherical all-electron ADC in vacuum')
    point = ops._origin(mol, origin, multipoles, semiclassical, angular_points)
    e = host(es.E)
    if (e.ndim != 1 or not e.size or e.dtype.kind != 'f' or not np.isfinite(e).all()
            or es.P.shape != e.shape or es.U.ndim != 2 or es.U.shape[1] != len(e)):
        raise ValueError('expected a finite real ADC spectrum')
    if indices is None:
        indices = range(len(e))
    groups = uadc_population._groups(e, indices, group_degenerate, degeneracy_tol)
    selected = [i for g in groups for i in g]
    if np.any(e[selected] <= 0.):
        raise ValueError('optical absorption requires positive transition energies')
    if getattr(es, 'truncated_multiplet', False) and len(e)-1 in selected:
        raise ValueError('incomplete degenerate CVS group, increase nroots')
    if restricted:
        adc_population._check_roots(es, selected)
    else:
        uadc_population._check_roots(adc, xp, es, selected)
    rho = _density(adc, es, xp, restricted, selected)
    offsets = np.cumsum([0] + list(map(len, groups)))
    slices = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
    if restricted:
        _restricted_metric(es, groups, slices, rho, xp)
    energy = e[selected]
    for rows in slices:
        energy[rows] = energy[rows].mean()

    def contract(integrals, odd):
        # The same ordered density contains even and odd parts, unlike
        # the X+Y and X-Y amplitudes in linear-response TDHF.
        op = xp.asarray(integrals)
        return host(rho.reshape(len(energy), -1) @ op.reshape(len(op), -1).T)

    # Fit a common displacement per group. Separate optima would depend
    # on the arbitrary basis chosen in a repeated eigenspace.
    result = ops._properties(mol, energy, point, xp, contract, rho.__getitem__,
                             multipoles, semiclassical, angular_points,
                             circular=semiclassical, adjusted_groups=slices)
    for gauge, key, weight in [('length', 'dipole', energy), ('velocity', 'velocity', 1./energy)]:
        x = result[key]
        result['f_'+gauge+'_tensor'] = 2*weight[:, None, None]*x[:, :, None]*x[:, None, :]
    if group_degenerate:
        _collapse(result, slices)
    # e_ev is the line energy consumed by ecd.spectrum.
    result.update(groups=groups, method=method, reference='RHF' if restricted else 'UHF',
                  e_ev=result['energy_ev'])
    return result


def polarized(result, polarization, *, gauge='length'):
    """Dipole absorption for a real, nonzero linear polarization direction."""
    p = np.asarray(polarization)
    if gauge not in ('length', 'velocity'):
        raise ValueError('gauge must be length or velocity')
    if p.shape != (3,) or p.dtype.kind not in 'iuf' or not np.isfinite(p).all() or not p.any():
        raise ValueError('expected a nonzero finite real polarization vector')
    p = p.astype(float)
    p /= np.max(np.abs(p))
    p /= np.linalg.norm(p)
    return np.einsum('i,nij,j->n', p, result['f_'+gauge+'_tensor'], p)

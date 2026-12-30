"""One-photon absorption and ECD from full EE-ADC(2) ISR transition densities.

Use analyze(adc) for ground-state absorption and transient(adc, initial)
for excited-state absorption after an RHF or UHF valence or CVS-EE solve.
Results are host arrays compatible with ops.spectrum and ecd.spectrum.
See docs/M3_ADC_OPS.md and docs/M3_ADC_ESA.md for conventions.
"""
from itertools import product
from numbers import Integral

import numpy as np
from pyscf.adc import radc

from . import _adc_esa, adc_population, ops, uadc_population
from ._population import host
from .ops import spectrum

__all__ = ['analyze', 'transient', 'transition_density', 'polarized', 'spectrum']


def _restricted_metric(es, groups, slices, data, xp):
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
        block = data[rows]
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


def _states(adc, indices, group_degenerate, degeneracy_tol):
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
        label = 'triplet' if hasattr(es, 'triplet_dimension') else 'CVS'
        raise ValueError(f'incomplete degenerate {label} group, increase nroots')
    if restricted:
        adc_population._check_roots(es, selected)
    else:
        uadc_population._check_roots(adc, xp, es, selected)
    offsets = np.cumsum([0] + list(map(len, groups)))
    slices = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
    return xp, es, restricted, method, groups, slices, selected


def _optical(mol, energy, point, xp, rho, multipoles, semiclassical, angular_points, slices):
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
    return result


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
    xp, es, restricted, method, groups, slices, selected = _states(
        adc, indices, group_degenerate, degeneracy_tol)
    point = ops._origin(es.mol, origin, multipoles, semiclassical, angular_points)
    rho = _density(adc, es, xp, restricted, selected)
    if restricted:
        _restricted_metric(es, groups, slices, rho, xp)
    energy = host(es.E)[selected]
    for rows in slices:
        energy[rows] = energy[rows].mean()
    result = _optical(es.mol, energy, point, xp, rho, multipoles, semiclassical,
                      angular_points, slices)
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


def _pair_density(adc, data, pairs, *, spin=False):
    xp, es, restricted, _, groups, slices, selected = data
    # Reuse the ground transition checks, including active-space consistency
    # for both spin channels and the stored length oscillator strengths.
    _density(adc, es, xp, restricted, selected)
    vectors = es.U[:, selected].T.copy()
    if restricted:
        # Restricted solver columns are on the host, including the GPU solver.
        _restricted_metric(es, groups, slices, vectors, np)
    pos = {root: i for i, root in enumerate(selected)}
    return _adc_esa.densities(es, xp, restricted, vectors,
                              [(pos[i], pos[j]) for i, j in pairs], spin=spin)


def transition_density(adc, initial, final, *, spin_resolved=False, degeneracy_tol=1.e-8):
    """Return D for <initial|O|final> = Tr(O D) between two isolated EE roots.

    Both directions are allowed. Root indices are zero-based. The result is
    a host AO matrix, or two matrices (alpha, beta) for spin_resolved=True.
    Use transient with group_degenerate=True for invariant grouped strengths.
    """
    if not isinstance(spin_resolved, (bool, np.bool_)):
        raise ValueError('spin_resolved must be boolean')
    data = _states(adc, (initial, final), False, degeneracy_tol)
    rho = _pair_density(adc, data, [(initial, final)], spin=spin_resolved)
    return host(rho[..., 0, :, :].swapaxes(-2, -1))


def _lines(groups, e, initial):
    all_pairs = isinstance(initial, str) and initial == 'all'
    if not all_pairs and (not isinstance(initial, Integral) or isinstance(initial, bool)
                          or not any(initial in g for g in groups)):
        raise ValueError("initial must be a selected zero-based ADC index or 'all'")
    levels = {g: e[list(g)].mean() for g in groups}
    lines, skipped = [], []
    ordered = sorted(groups, key=lambda g: (levels[g], g))
    for n, left in enumerate(ordered):
        if not all_pairs and initial not in left:
            continue
        for right in ordered[n+1:]:
            gap = levels[right]-levels[left]
            if gap <= 1.e-8:
                skipped.append((left, right))
            else:
                lines.append((gap, left, right))
    if not lines:
        raise ValueError('no higher excited state separated by more than 1e-8 Eh')
    return sorted(lines), tuple(skipped)


def transient(adc, initial=0, *, indices=None, origin='mass', multipoles=True,
              semiclassical=False, angular_points=110, group_degenerate=False,
              degeneracy_tol=1.e-8, return_density=False):
    """Upward EE-ADC(2) lines with ordered second-order ISR transition densities.

    ADC root indices are zero-based. Select an initial root or 'all' for
    every upward pair among indices (all computed roots by default).
    For a repeated eigenvalue, select the complete group and request
    group_degenerate=True. This averages populations within the initial
    group, sums over the final group and omits basis-dependent amplitudes.
    initial_groups and final_groups contain the full labels for each line.

    For isolated roots return_density=True adds host AO matrices with
    <initial|O|final> = Tr(O D). Other optical fields follow analyze.
    See docs/M3_ADC_ESA.md for orientation and perturbation orders.
    """
    if not isinstance(return_density, (bool, np.bool_)):
        raise ValueError('return_density must be boolean')
    if group_degenerate and return_density:
        raise ValueError('individual densities are undefined for grouped spectra')
    data = _states(adc, indices, group_degenerate, degeneracy_tol)
    xp, es, restricted, method, groups, _, _ = data
    point = ops._origin(es.mol, origin, multipoles, semiclassical, angular_points)
    e = host(es.E)
    lines, skipped = _lines(groups, e, initial)
    pairs, slices, energy = [], [], []
    for gap, left, right in lines:
        start = len(pairs)
        pairs.extend(product(left, right))
        slices.append(slice(start, len(pairs)))
        energy.extend([gap]*(len(pairs)-start))

    rho = _pair_density(adc, data, pairs)
    result = _optical(es.mol, np.asarray(energy), point, xp, rho, multipoles,
                      semiclassical, angular_points, slices)
    if group_degenerate:
        _collapse(result, slices)
        size = np.array([len(g) for _, g, _ in lines])
        for key, value in result.items():
            if key.startswith(('f_', 'R_', 'df_')):
                value /= size.reshape((-1,)+(1,)*(value.ndim-1))
    if return_density:
        result['transition_density'] = host(rho.swapaxes(1, 2))
    result.update(initial=np.array([i[0] for _, i, _ in lines]),
                  final=np.array([j[0] for _, _, j in lines]),
                  initial_groups=tuple(i for _, i, _ in lines),
                  final_groups=tuple(j for _, _, j in lines),
                  skipped_groups=skipped, root_energy=e.copy(), e_ev=result['energy_ev'],
                  method=method, reference='RHF' if restricted else 'UHF')
    return result

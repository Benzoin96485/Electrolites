"""Electric transition moments of CAS/RAS manifolds in the length and velocity forms."""

import numpy as np
from pyscf.data.nist import ALPHA

from . import ops
from ._population import host


def operators(result, m, mix, quadrupole, velocity):
    """Transform the six independent Cartesian moments per symmetric tensor.

    Keep the raw second moment (including the trace) for translations.
    The contraction with the transverse photon projects out the trace.
    The odd operators omit the -i multiplying a gradient in the momentum.
    """
    mol, origin = m.mol, result['origin']
    a, b = np.triu_indices(3)
    if quadrupole:
        with mol.with_common_orig(origin):
            rr = mol.intor('int1e_rr', comp=9)[3*a+b]
        xyz = mol.atom_coords()-origin
        inactive = m.mo[:, :m.sizes[0]]
        fixed = mol.atom_charges() @ (xyz[:, a]*xyz[:, b])
        fixed -= 2*np.einsum('xij,ik,jk->x', rr, inactive, inactive)
        q = mix(rr, False)
        k = np.arange(q.shape[1])
        q[:, k, k] += fixed[:, None]
        result['quadrupoles'] = _unpack(q, a, b)
        del q, rr
    if velocity:
        result['velocities'] = mix(-mol.intor('int1e_ipovlp', comp=3), True)
        if quadrupole:
            with mol.with_common_orig(origin):
                rp = mol.intor('int1e_irp', comp=9)
            result['velocity_quadrupoles'] = _unpack(mix(rp[3*a+b]+rp[3*b+a], True), a, b)


def _unpack(q, a, b):
    out = np.empty((3, 3, *q.shape[1:]), dtype=q.dtype)
    out[a, b] = out[b, a] = q
    return out


def _quadrupole(out, gauge, f, cross=None, total=None):
    p = out['line_population']
    out['f_quadrupole_'+gauge+'_unweighted'] = f
    out['f_quadrupole_'+gauge] = f*p
    if cross is not None:
        out['f_interference_'+gauge] = cross*p
    out['f_electric_'+gauge] = (out['f_'+gauge]+f*p if total is None else total*p)


def lines(out, result, low, high, population):
    """Isotropic one-photon strengths. Both directions use the lower state as bra."""
    e = out['energy']
    out.update(origin=result['origin'], line_population=population)
    if 'velocities' in result:
        v = result['velocities'][:, low, high].T
        # SOC transition moments are complex even for real orbitals.
        f = (2./3)*(abs(v)**2).sum(axis=1)/e
        out.update(velocity=v, f_velocity_unweighted=f, f_velocity=population*f)
    for key, gauge in (('quadrupoles', 'length'), ('velocity_quadrupoles', 'velocity')):
        if key in result:
            q = result[key][:, :, low, high].transpose(2, 0, 1)
            out['quadrupole_'+gauge] = q
            scale = e**3 if gauge == 'length' else e
            f = ALPHA**2*scale*(abs(ops._traceless(q))**2).sum(axis=(1, 2))/20
            _quadrupole(out, gauge, f)
    if 'rate' in out and 'quadrupole_length' in out:
        out['rate_quadrupole'] = 2*ALPHA**3*e**2*out['f_quadrupole_length']
        out['rate_electric'] = out['rate']+out['rate_quadrupole']


def transverse(direction, polarization):
    """Propagation direction and a selected mode or orthogonal transverse pair."""
    n = host(direction)
    if (n.shape != (3,) or n.dtype.kind not in 'iuf' or not np.isfinite(n).all()
            or abs(np.linalg.norm(n)-1) > 1.e-9):
        raise ValueError('direction must be a real unit three-vector')
    n = n.astype(float)
    if polarization is None:
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        return n, np.array([u, np.cross(n, u)])
    pol = host(polarization)
    if (pol.shape != (3,) or pol.dtype.kind not in 'iufc' or not np.isfinite(pol).all()
            or abs(np.linalg.norm(pol)-1) > 1.e-9 or abs(n @ pol) > 1.e-9):
        raise ValueError('polarization must be a transverse unit three-vector')
    return n, pol.astype(complex)[None]


def polarized(result, direction, polarization=None):
    """Directional E1 and optional E2 oscillator strengths for a fixed sample.

    Supply lines from cas_xray.couple or emission, a real propagation
    unit vector and a perpendicular polarization unit vector, possibly
    complex. None averages two orthogonal incident modes (or both analyzer
    channels for emission). Uses e^(i k.r - i omega t) for incident light
    and its conjugate for outgoing light. f_length stays E1. f_electric_length
    includes coherent E1/E2 interference, reported as f_interference_length.
    Emission rates are differential in atomic units per steradian and SUM
    the two transverse modes for an unspecified analyzer.
    """
    n, pol = transverse(direction, polarization)
    out = {k: result[k] for k in ('initial', 'final', 'populations', 'energy', 'energy_ev',
                                  'levels', 'origin', 'dipole', 'velocity',
                                  'quadrupole_length', 'quadrupole_velocity') if k in result}
    emission = 'levels' in out
    idx = np.searchsorted(out['levels'], out['initial']) if emission else out['initial']
    p = out['populations'][idx]
    e = out['energy']
    out.update(direction=n, polarization=None if polarization is None else pol[0],
               line_population=p)
    for gauge, name in (('length', 'dipole'), ('velocity', 'velocity')):
        if name not in out:
            continue
        # <low|O|high>. The absorption amplitude is the complex conjugate.
        d = out[name] @ pol.conj().T
        scale = 2*e if gauge == 'length' else 2/e
        f = scale*(abs(d)**2).mean(axis=1)
        out['f_unweighted' if name == 'dipole' else 'f_velocity_unweighted'] = f
        out['f_'+gauge] = f*p
        q = out.get('quadrupole_'+gauge)
        if q is not None:
            a = (-.5j*ALPHA*e[:, None])*((q @ n) @ pol.conj().T)
            _quadrupole(out, gauge, scale*(abs(a)**2).mean(axis=1),
                        2*scale*(d.conj()*a).real.mean(axis=1),
                        scale*(abs(d+a)**2).mean(axis=1))
    if emission:
        factor = len(pol)*ALPHA**3*e**2/(4*np.pi)
        out['rate_per_sr'] = factor*out['f_length']
        if 'quadrupole_length' in out:
            out['rate_quadrupole_per_sr'] = factor*out['f_quadrupole_length']
            out['rate_interference_per_sr'] = factor*out['f_interference_length']
            out['rate_electric_per_sr'] = factor*out['f_electric_length']
    return out


def spectrum(result, grid_ev, *, fwhm_ev=1., shift_ev=0., gauge='length', model='dipole',
             quantity='oscillator'):
    """Gaussian oscillator-strength or spontaneous emission rate density per eV.

    model='dipole' uses E1, 'quadrupole' E2 and 'electric' their sum.
    For polarized lines 'electric' includes E1/E2 interference. Use
    'interference' to see just that signed contribution. The gauge may
    be 'length' or 'velocity' if the corresponding moments were computed.
    quantity='rate' uses length-form XES rates in atomic units, per
    steradian for polarized data. The default is quantity='oscillator'.
    """
    if quantity == 'rate':
        if gauge != 'length' or 'levels' not in result:
            raise ValueError("quantity='rate' requires length-form emission lines")
        key = 'rate' if model == 'dipole' else 'rate_'+model
        if 'direction' in result:
            key += '_per_sr'
    elif quantity == 'oscillator':
        if model not in ('dipole', 'quadrupole', 'electric', 'interference'):
            return ops.spectrum(result, grid_ev, fwhm_ev=fwhm_ev, shift_ev=shift_ev,
                                gauge=gauge, model=model)
        key = 'f_'+gauge if model == 'dipole' else f'f_{model}_{gauge}'
    else:
        raise ValueError("quantity must be 'oscillator' or 'rate'")
    if key not in result:
        raise ValueError(f'{key} was not computed')
    # An emission table can contain hundreds of thousands of lines.
    # Bound the size of the temporary Gaussian arrays to one million points.
    energy, strength = result['energy_ev'], result[key]
    block = max(1, 1_000_000//max(1, np.size(grid_ev)))
    y = 0.
    for j in range(0, max(1, len(energy)), block):
        part = {'energy_ev': energy[j:j+block], 'f_'+gauge: strength[j:j+block]}
        y += ops.spectrum(part, grid_ev, fwhm_ev=fwhm_ev, shift_ev=shift_ev, gauge=gauge)
    return y

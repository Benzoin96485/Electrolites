"""One-photon absorption beyond the electric dipole approximation.

Real molecular RHF/RKS references. See docs/M3_OPS.md for the origin
dependence, conventions, Fourier integrals and comparison to ORCA.
"""
from numbers import Integral

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from ._population import array_module, host
from .ecd import AU2CGS_R, gauge_origin
from .soc_td import _bilinear, _read_active, _reference

__all__ = ['analyze', 'transient', 'spectrum']


def _traceless(q):
    return q - np.trace(q, axis1=-2, axis2=-1)[..., None, None]*np.eye(3)/3


def _axial(a):
    return a[..., [1, 2, 0], [2, 0, 1]] - a[..., [2, 0, 1], [1, 2, 0]]


def _dot(a, b):
    return np.einsum('ni,ni->n', a, b)


def _adjusted(e, d, v, q, m, origin):
    """Minimize length Q² + M² independently for each transition.

    Under a displacement s the moments lose s d^T + d s^T and s x v.
    Solve for the minimum-norm displacement, including rank-deficient
    problems. No displacement is needed for two vanishing dipoles.
    """
    basis = np.eye(3)
    dv = np.cross(basis[None], v[:, None]) / np.sqrt(6.)
    dq = basis[None, :, :, None]*d[:, None, None, :]
    dq = _traceless(dq+dq.swapaxes(-1, -2))*e[:, None, None, None]/np.sqrt(20.)
    design = np.concatenate((dv, dq.reshape(len(e), 3, 9)), axis=2)
    target = np.column_stack((m/np.sqrt(6.), _traceless(q).reshape(len(e), 9)
                              * e[:, None]/np.sqrt(20.)))
    shift = np.zeros_like(m)
    for i, (a, b) in enumerate(zip(design, target)):
        if np.linalg.norm(a) > 1e-12:
            shift[i] = np.linalg.lstsq(a.T, b, rcond=1e-12)[0]
    terms = (target-np.einsum('ni,nij->nj', shift, design))**2
    scale = ALPHA**2*e
    return origin+shift, scale*terms[:, :3].sum(axis=1), scale*terms[:, 3:].sum(axis=1)


def _expansion(result, q, a, octupole, b):
    """Isotropic strengths through second order in the photon wave vector.

    a_ij and b_ijk are the antisymmetrized r_i grad_j and r_i r_j grad_k
    matrix elements. Only two traces of the latter enter the average.
    """
    e, d, v = result['energy'], result['dipole'], result['velocity']
    m = _axial(a)
    qv = a+a.swapaxes(1, 2)
    scale = ALPHA**2*e

    def quadrupole(t):
        return scale*(_traceless(t)**2).sum(axis=(1, 2))/20

    fm = scale*_dot(m, m)/6
    fq = quadrupole(e[:, None, None]*q)
    fp = quadrupole(qv)
    # The rank-three terms include the dipole interference with both
    # electric octupole and magnetic quadrupole, with their signs intact.
    u = np.einsum('niik->nk', b)
    t = np.einsum('niki->nk', b)
    f_do = -2/45*scale*e**2*_dot(d, np.einsum('niik->nk', octupole))
    f_po = -2/45*scale*_dot(v, u+2*t)
    f_dm = 2/9*scale*e*_dot(d, t-u)
    f_pm = 2/9*scale*_dot(v, t-u)
    origin, adj_m, adj_q = _adjusted(e, d, v, q, m, result['origin'])
    fl = result['f_length']+fm+fq
    fv = result['f_velocity']+fm+fp
    result.update(angular_momentum=m, quadrupole_length=q, quadrupole_velocity=qv,
                  f_magnetic=fm, f_quadrupole_length=fq, f_quadrupole_velocity=fp,
                  f_combined_length=fl, f_combined_velocity=fv,
                  adjusted_origin=origin, f_adjusted_magnetic=adj_m,
                  f_adjusted_quadrupole=adj_q, f_adjusted=result['f_length']+adj_m+adj_q,
                  f_do=f_do, f_dm=f_dm, f_po=f_po, f_pm=f_pm,
                  f_second_length=fl+f_do+f_dm, f_second_velocity=fv+f_po+f_pm)


def _plane_wave(mol, e, transition_density, points, xp):
    """Isotropic finite-wavelength strengths from transverse plane waves."""
    from pyscf.dft.LebedevGrid import MakeAngularGrid
    from pyscf.gto.ft_ao import ft_aopair

    # Integration by parts gives FT(grad i x grad j) = i k x FT(i grad j).
    # Squaring the transverse vector sums both orthogonal polarizations.
    grid = MakeAngularGrid(int(points))
    directions = np.ascontiguousarray(grid[:, :3])
    weights = xp.asarray(grid[:, 3])
    # Limit a batch of complex three-component AO pairs to about 64 MiB.
    block = max(1, (64 << 20)//(3*mol.nao**2*16))
    f = xp.empty(len(e))
    for n, omega in enumerate(e):
        k = ALPHA*omega
        density = transition_density(n).ravel()
        total = xp.zeros(())
        for start in range(0, len(grid), block):
            sl = slice(start, start+block)
            pair = ft_aopair(mol, k*directions[sl], intor='GTO_ft_pxp', comp=3)
            op = xp.asarray(pair.reshape(3, len(pair[0]), -1))
            amplitude = op @ density
            total += (abs(amplitude)**2).sum(axis=0) @ weights[sl]
            del op, pair
        f[n] = total/(omega*k*k)
    return host(f)


def _check(td, origin, root_tol, multipoles, semiclassical, angular_points, *, excited=False):
    mf = td._scf
    mol, occ, no = _reference(mf)
    if (not isinstance(getattr(td, 'singlet', None), (bool, np.bool_))
            or (not excited and not td.singlet)
            or mol.cart or np.any(mol.atom_charges() == 0) or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'with_df', None) is not None or not np.all(occ[:no] == 2)
            or getattr(td, 'with_solvent', None) is not None or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires conventional spherical closed-shell singlet response '
                                  'with occupied MOs before virtuals')
    if not np.isfinite(root_tol) or root_tol <= 0:
        raise ValueError('root_tol must be finite and positive')
    if not all(isinstance(k, (bool, np.bool_)) for k in (multipoles, semiclassical)):
        raise ValueError('multipoles and semiclassical must be booleans')
    if semiclassical:
        from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
        if (not isinstance(angular_points, Integral) or angular_points < 6
                or angular_points not in LEBEDEV_NGRID):
            raise ValueError('choose a Lebedev angular grid with at least six points')
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    return no, len(occ), point


def _read_roots(roots, occupied, virtual, root_tol):
    mf = roots._scf
    c = mf.mo_coeff
    xp = array_module(c)
    ci, ca = c[:, occupied], c[:, virtual]
    if getattr(roots, 'donors', None) is not None:
        ci = c[:, :roots.donors.shape[0]] @ roots.donors
    e, unit, plus, tda = _read_active(roots, ci.shape[1], ca.shape[1], xp)
    if plus.dtype.kind == 'c':
        raise NotImplementedError('real X,Y amplitudes are required')
    if tda:
        xy = minus = plus
    else:
        xy = np.sqrt(2.)*xp.stack([xp.stack((x, y)) for x, y in roots.xy])
        minus = xy[:, 0]-xy[:, 1]
    z = xy.reshape(len(e), -1)
    action, _ = roots.gen_vind()
    err = host(abs(action(z)-xp.asarray(e)[:, None]*z).max(axis=1))
    if not np.isfinite(err).all() or err.max() > root_tol:
        raise ValueError('projected eigenvector residual exceeds root_tol')

    return ci, ca, e, unit, plus, minus, tda, err


def _properties(mol, e, point, xp, contract, density, multipoles, semiclassical, angular_points):
    with mol.with_common_orig(point):
        d = contract(mol.intor_symmetric('int1e_r', comp=3), False)
    v = contract(-mol.intor('int1e_ipovlp', comp=3), True)
    result = dict(energy=e, energy_ev=e*HARTREE2EV, dipole=d, velocity=v,
                  f_length=(2./3)*e*(d*d).sum(axis=1), f_velocity=(2./3)*(v*v).sum(axis=1)/e,
                  origin=point, backend='cpu' if xp is np else 'gpu')
    if multipoles:
        def moment(tag, rank, odd=False):
            ints = mol.intor(tag, comp=3**rank)
            if odd:
                ints = .5*(ints-ints.transpose(0, 2, 1))
            return contract(ints, odd).reshape((len(e),)+(3,)*rank)

        with mol.with_common_orig(point):
            _expansion(result, moment('int1e_rr', 2), moment('int1e_irp', 2, True),
                       moment('int1e_rrr', 3), moment('int1e_irrp', 3, True))
    if semiclassical:
        result['f_semiclassical'] = _plane_wave(mol, e, density, angular_points, xp)
        result['angular_points'] = int(angular_points)
    if not all(np.isfinite(x).all() for x in result.values() if isinstance(x, np.ndarray)):
        raise RuntimeError('nonfinite transition moments or oscillator strengths')
    return result


def _excited(roots, orbitals, initial, point, multipoles, semiclassical, angular_points):
    """Spin-free <I|O|J> among orthonormal singles of one multiplicity."""
    ci, ca, e, unit, _, _, tda, err = orbitals
    if not tda:
        raise NotImplementedError('transient spectra require CIS/TDA roots')
    # Preserve one-based root labels even when the solver returns unsorted roots.
    all_pairs = isinstance(initial, str) and initial == 'all'
    if all_pairs:
        order = np.argsort(e, kind='stable')
        i, j = (order[idx] for idx in np.triu_indices(len(e), 1))
        left = unit
    elif isinstance(initial, Integral) and not isinstance(initial, bool) and 1 <= initial <= len(e):
        start = int(initial)-1
        j = np.flatnonzero((e >= e[start]) & (np.arange(len(e)) != start))
        i = np.full_like(j, start)
        left = unit[start:start+1]
    else:
        raise ValueError("initial must be a one-based excited root or 'all'")
    gap = e[j]-e[i]
    # The velocity-gauge formula divides by the transition frequency.
    keep = gap > 1e-8
    if not np.any(keep):
        raise ValueError('no higher excited state separated by more than 1e-8 Eh')
    skipped = np.column_stack((i[~keep], j[~keep]))+1
    idx = np.flatnonzero(keep)[np.argsort(gap[keep], kind='stable')]
    i, j = i[idx], j[idx]
    xp = array_module(ci)
    c = xp.hstack((ci, ca))
    bra = xp.asarray(i) if all_pairs else 0
    ket = xp.asarray(j)

    def contract(integrals, odd):
        # Particle VV minus the transposed hole OO block. The reference
        # expectation value drops out between distinct orthogonal states.
        op = c.T @ xp.asarray(integrals) @ c
        m = _bilinear(left, unit, op, -1., xp)
        return host(m[:, bra, ket].T)

    def density(n):
        x, y = unit[i[n]], unit[j[n]]
        return ca @ (x.T @ y) @ ca.T - ci @ (y @ x.T) @ ci.T

    result = _properties(roots.mol, gap[idx], point, xp, contract, density,
                         multipoles, semiclassical, angular_points)
    result.update(initial=i+1, final=j+1, skipped_pairs=skipped, root_energy=e,
                  root_residual=err, singlet=bool(roots.singlet), tda=True)
    if multipoles:
        m = result['angular_momentum']
        result['R_length'] = .5*_dot(result['dipole'], m)
        result['R_velocity'] = .5*_dot(result['velocity'], m)/result['energy']
        for gauge in ('length', 'velocity'):
            result['R_'+gauge+'_cgs'] = result['R_'+gauge]*AU2CGS_R
    return result


def _sticks(roots, occupied, virtual, point, root_tol, multipoles, semiclassical, angular_points,
            *, transient=None):
    orbitals = _read_roots(roots, occupied, virtual, root_tol)
    ci, ca, e, unit, plus, minus, tda, err = orbitals
    xp = array_module(ci)

    def contract(integrals, odd):
        amplitudes = minus if odd else plus
        op = ci.T @ xp.asarray(integrals) @ ca
        return host(np.sqrt(2.)*(amplitudes.reshape(len(e), -1)
                                 @ op.reshape(len(op), -1).T))

    def density(n):
        return np.sqrt(2.)*(ci @ minus[n] @ ca.T)

    result = _properties(roots.mol, e, point, xp, contract, density,
                         multipoles, semiclassical, angular_points)
    result.update(donor_weight=host((unit*unit).sum(axis=2)), root_residual=err, tda=tda)
    if transient is not None:
        result['transient'] = _excited(roots, orbitals, transient, point, multipoles,
                                       semiclassical, angular_points)
    return result


def _all_orbitals(td, no, nmo):
    from ._frozen_td import core_count
    if core_count(getattr(td, 'frozen', None), host(td._scf.mo_occ), no):
        raise NotImplementedError('use xas.analyze for a restricted orbital window')
    if array_module(td._scf.mo_coeff) is np:
        from pyscf.tdscf import rhf, rks
    else:
        from gpu4pyscf.tdscf import rhf, rks
    if isinstance(td, rks.CasidaTDDFT) or not isinstance(td, (rhf.TDA, rhf.TDHF)):
        raise NotImplementedError('use TDA or the full X,Y response operator')
    return slice(0, no), slice(no, nmo)


def analyze(td, *, origin='mass', multipoles=True, semiclassical=False, angular_points=110,
            root_tol=1e-6):
    """Analyze an existing all-orbital singlet TDA or full X,Y response.

    Multipoles include the squared magnetic dipole and electric quadrupole,
    a per-state adjusted origin and both second-order interference terms.
    Only the complete velocity expansion has exact origin cancellation in
    a finite orbital basis. Set semiclassical=True for the unexpanded
    transverse plane-wave strength averaged on a Lebedev grid. Results
    are NumPy arrays in atomic units except for energy_ev and the
    dimensionless oscillator strengths. See docs/M3_OPS.md.
    """
    no, nmo, point = _check(td, origin, root_tol, multipoles, semiclassical, angular_points)
    return _sticks(td, *_all_orbitals(td, no, nmo), point, root_tol, multipoles,
                   semiclassical, angular_points)


def transient(td, initial=1, *, origin='mass', multipoles=False, semiclassical=False,
              angular_points=110, root_tol=1e-6):
    """Upward transitions from one excited root (one-based) or 'all'.

    Pass converged all-orbital restricted CIS/TDA roots of one multiplicity.
    The returned initial and final indices are one-based, ordered by the
    energy gap. Gaps at most 1e-8 Eh are omitted and listed in skipped_pairs.
    Optional multipoles include length and velocity ECD strengths. For a
    core window pass transient=initial to xas.analyze instead.
    """
    no, nmo, point = _check(td, origin, root_tol, multipoles, semiclassical, angular_points,
                            excited=True)
    orbitals = _read_roots(td, *_all_orbitals(td, no, nmo), root_tol)
    return _excited(td, orbitals, initial, point, multipoles, semiclassical, angular_points)


def spectrum(result, grid_ev, *, fwhm_ev=1., shift_ev=0., gauge='length', model='dipole'):
    """Gaussian oscillator-strength density per eV with a plotting-only shift.

    For 'dipole', 'combined' or 'second' strengths, gauge selects length
    or velocity. 'adjusted' is the optimized length sum. 'semiclassical'
    uses the full plane-wave intensity. Neither uses the gauge selector.
    Signed second-order intensities are retained without clipping.
    """
    grid = np.asarray(grid_ev, dtype=float)
    if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
        raise ValueError('grid_ev must be a finite, nonempty one-dimensional grid')
    if not np.isfinite(fwhm_ev) or fwhm_ev <= 0 or not np.isfinite(shift_ev):
        raise ValueError('specify a positive finite FWHM and a finite shift in eV')
    if gauge not in ('length', 'velocity'):
        raise ValueError('gauge must be length or velocity')
    keys = dict(dipole='f_'+gauge, combined='f_combined_'+gauge, second='f_second_'+gauge,
                adjusted='f_adjusted', semiclassical='f_semiclassical')
    if model not in keys or keys[model] not in result:
        raise ValueError('unknown spectrum model or requested strengths were not computed')
    sigma = fwhm_ev / np.sqrt(8*np.log(2.))
    delta = grid[:, None] - (result['energy_ev']+shift_ev)
    peaks = np.exp(-.5*(delta/sigma)**2)
    return (peaks @ result[keys[model]])/(sigma*np.sqrt(2*np.pi))

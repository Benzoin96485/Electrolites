"""One-photon absorption beyond the electric dipole approximation.

Real molecular RHF/RKS and UHF/UKS references. See docs/M3_OPS.md for the origin
dependence, conventions, Fourier integrals and comparison to ORCA.
"""
from numbers import Integral

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import _utd
from ._population import array_module, host
from .ecd import AU2CGS_R, gauge_origin
from .soc_td import _bilinear, _read_active, _reference

__all__ = ['analyze', 'transient', 'spectrum']


def _traceless(q):
    return q - np.trace(q, axis1=-2, axis2=-1)[..., None, None]*np.eye(3)/3


def _axial(a):
    return a[..., [1, 2, 0], [2, 0, 1]] - a[..., [2, 0, 1], [1, 2, 0]]


def _dot(a, b):
    # The real part serves complex two-component moments.
    return np.einsum('ni,ni->n', a.conj(), b).real


def _adjusted(e, d, v, q, m, origin, *, groups=None):
    """Minimize length Q² + M² independently for each transition.

    Under a displacement s the moments lose s d^T + d s^T and s x v.
    Solve for the minimum-norm displacement, including rank-deficient
    problems. No displacement is needed for two vanishing dipoles.
    Optional slices group equal-energy lines at one common origin.
    """
    basis = np.eye(3)
    dv = np.cross(basis[None], v[:, None]) / np.sqrt(6.)
    dq = basis[None, :, :, None]*d[:, None, None, :]
    dq = _traceless(dq+dq.swapaxes(-1, -2))*e[:, None, None, None]/np.sqrt(20.)
    design = np.concatenate((dv, dq.reshape(len(e), 3, 9)), axis=2)
    target = np.column_stack((m/np.sqrt(6.), _traceless(q).reshape(len(e), 9)
                              * e[:, None]/np.sqrt(20.)))
    shift = np.zeros(m.shape)
    if groups is None:
        groups = (slice(i, i+1) for i in range(len(e)))
    for group in groups:
        a = design[group].transpose(1, 0, 2).reshape(3, -1)
        b = target[group].ravel()
        if np.iscomplexobj(a) or np.iscomplexobj(b):
            a, b = np.hstack((a.real, a.imag)), np.hstack((b.real, b.imag))
        if np.linalg.norm(a) > 1e-12:
            shift[group] = np.linalg.lstsq(a.T, b, rcond=1e-12)[0]
    terms = abs(target-np.einsum('ni,nij->nj', shift, design))**2
    scale = ALPHA**2*e
    return origin+shift, scale*terms[:, :3].sum(axis=1), scale*terms[:, 3:].sum(axis=1)


def _expansion(result, q, a, octupole, b, *, adjusted_groups=None, paired=False):
    """Isotropic strengths through second order in the photon wave vector.

    a_ij and b_ijk are the antisymmetrized r_i grad_j and r_i r_j grad_k
    matrix elements. Only two traces of the latter enter the average.
    Paired moments stack forward and transposed reverse transitions.
    """
    e, d, v = result['energy'], result['dipole'], result['velocity']
    m = _axial(a)
    qv = a+a.swapaxes(1, 2)
    scale = ALPHA**2*e

    def product(left, right):
        if not paired:
            return _dot(left, right)
        n = len(e)
        return .5*(_dot(left[:n], right[n:])+_dot(left[n:], right[:n]))

    def quadrupole(t):
        traceless = _traceless(t).reshape(len(t), 9)
        return scale*product(traceless, traceless)/20

    fm = scale*product(m, m)/6
    fq = e**2*quadrupole(q)
    fp = quadrupole(qv)
    # The rank-three terms include the dipole interference with both
    # electric octupole and magnetic quadrupole, with their signs intact.
    u = np.einsum('niik->nk', b)
    t = np.einsum('niki->nk', b)
    f_do = -2/45*scale*e**2*product(d, np.einsum('niik->nk', octupole))
    f_po = -2/45*scale*product(v, u+2*t)
    f_dm = 2/9*scale*e*product(d, t-u)
    f_pm = 2/9*scale*product(v, t-u)
    if not paired:
        origin, adj_m, adj_q = _adjusted(e, d, v, q, m, result['origin'], groups=adjusted_groups)
        result.update(adjusted_origin=origin, f_adjusted_magnetic=adj_m,
                      f_adjusted_quadrupole=adj_q, f_adjusted=result['f_length']+adj_m+adj_q)
    fl = result['f_length']+fm+fq
    fv = result['f_velocity']+fm+fp
    # m here is <r x grad>, the negative of Im <L> in ecd.py.
    result['R_length'] = .5*product(d, m)
    result['R_velocity'] = .5*product(v, m)/e
    for gauge in ('length', 'velocity'):
        result['R_'+gauge+'_cgs'] = result['R_'+gauge]*AU2CGS_R
    result.update(angular_momentum=m, quadrupole_length=q, quadrupole_velocity=qv,
                  f_magnetic=fm, f_quadrupole_length=fq, f_quadrupole_velocity=fp,
                  f_combined_length=fl, f_combined_velocity=fv,
                  f_do=f_do, f_dm=f_dm, f_po=f_po, f_pm=f_pm,
                  f_second_length=fl+f_do+f_dm, f_second_velocity=fv+f_po+f_pm)


def _wave_step(mol):
    """Keep the interpolation interval short on the scale of the AO products."""
    extent = np.linalg.norm(mol.atom_coords(), axis=1).max()
    tail = max(np.sqrt((mol.bas_angular(i)+3)/mol.bas_exp(i).min()) for i in range(mol.nbas))
    return min(5.e-4, .02/(extent+tail))


def _wave_limit(mol, density, xp):
    """Velocity and its first spatial moment in the AO Fourier kernel's frame."""
    def evaluate(tag):
        return xp.asarray(mol.intor(tag).reshape(-1, mol.nao**2)) @ density

    with mol.with_common_orig((0., 0., 0.)):
        return -evaluate('int1e_ipovlp'), evaluate('int1e_irp').reshape(3, 3, *density.shape[1:])


def _wave_amplitude(mol, directions, k, density, xp, step, limit):
    """Contract the transverse AO pair integral, resolving its small-k limit."""
    from pyscf.gto.ft_ao import ft_aopair

    def contract(q):
        pair = ft_aopair(mol, q*directions, intor='GTO_ft_pxp', comp=3)
        if limit is not None:
            pair.real *= (k/q)**2
            pair.imag *= k/q
        return xp.asarray(pair.reshape(3, len(directions), -1)) @ density

    if limit is None:
        return contract(k)
    # Re(GTO_ft_pxp) vanishes as k² by cancellation. Interpolate Re/k²
    # and Im/k (both even) in k², anchored by exact AO moments at zero.
    # Separate the quadratures *before* contracting a possibly complex D.
    v, a = limit
    n = xp.asarray(directions)
    if density.ndim == 1:
        first = xp.cross(n, 1j*k*v+k*k*(n @ a)).T
    else:
        first = xp.stack([xp.cross(n, 1j*k*v[:, i]+k*k*(n @ a[:, :, i])).T
                          for i in range(density.shape[1])], axis=2)
    x = (k/step)**2
    amplitude = first*((1-x)*(1-x/4)*(1-x/9))
    weights = (x*(4-x)*(9-x)/24, -x*(1-x)*(9-x)/60, x*(1-x)*(4-x)/360)
    for j, weight in enumerate(weights, 1):
        amplitude += weight*contract(j*step)
    return amplitude


def _plane_wave(mol, e, transition_density, points, xp, *, circular=False, current=None, dual=None):
    """Isotropic finite-wavelength strengths from transverse plane waves."""
    from pyscf.dft.LebedevGrid import MakeAngularGrid

    # Integration by parts gives FT(grad i x grad j) = i k x FT(i grad j).
    # Squaring the transverse vector sums both orthogonal polarizations.
    grid = MakeAngularGrid(int(points))
    directions = np.ascontiguousarray(grid[:, :3])
    weights = xp.asarray(grid[:, 3])
    # Limit a batch of complex three-component AO pairs to about 64 MiB.
    block = max(1, (64 << 20)//(3*mol.nao**2*16))
    step = _wave_step(mol) if np.any(ALPHA*e < 5.e-4) else 0.
    f = xp.empty(len(e))
    if circular:
        df = xp.empty_like(f)
        normals = xp.asarray(directions)
    for n, omega in enumerate(e):
        k = ALPHA*omega
        density = transition_density(n).ravel()
        if dual is not None:
            density = xp.stack((density, dual(n).ravel()), axis=1)
        limit = _wave_limit(mol, density, xp) if k < step else None
        total = xp.zeros(())
        if circular:
            difference = xp.zeros(())
        for start in range(0, len(grid), block):
            sl = slice(start, start+block)
            amplitude = _wave_amplitude(mol, directions[sl], k, density, xp, step, limit)
            if current is not None:
                amplitude += current.amplitude(n, directions[sl], k, density)
            if dual is None:
                total += (abs(amplitude)**2).sum(axis=0) @ weights[sl]
                if circular:
                    cross = 2*xp.cross(amplitude.real.T, amplitude.imag.T)
            else:
                # Cross the two ordered transition amplitudes. A branch
                # with an almost dark left or right moment keeps its sign.
                left, right = amplitude[:, :, 0], amplitude[:, :, 1]
                total += (left.conj()*right).real.sum(axis=0) @ weights[sl]
                if circular:
                    cross = (xp.cross(left.real.T, right.imag.T)
                             + xp.cross(right.real.T, left.imag.T))
            if circular:
                # n . Im(A* x B) is unchanged by the common phase and
                # 90-degree transverse rotation of the Fourier kernel.
                difference += (normals[sl]*cross).sum(axis=1) @ weights[sl]
        f[n] = total/(omega*k*k)
        if circular:
            df[n] = difference/(omega*k*k)
    if circular:
        return host(f), host(df)
    return host(f)


def _check(td, origin, root_tol, multipoles, semiclassical, angular_points, *,
           excited=False, allow_casida=False, ecp_path=None, ecp_grid=None):
    if ecp_path is not None:
        from ._magnetic_ecp import check
        if ecp_path not in ('canonical', 'center', 'straight'):
            raise ValueError("ecp_path must be 'canonical', 'center' or 'straight'")
        # The diagnostic uses the same scalar-ECP reference restrictions.
        check(td.mol, 'center' if ecp_path == 'canonical' else ecp_path)
    if ecp_grid is not None:
        if not semiclassical or ecp_path not in ('center', 'straight'):
            raise ValueError('ecp_grid requires a nonlocal semiclassical current')
        from ._ecp_wave import validate_grid
        validate_grid(ecp_grid)
    scalar_ecp = ecp_path is not None
    mf = td._scf
    mol = mf.mol
    if (mol.cart or np.any(mol.atom_charges() == 0) or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'with_df', None) is not None
            or getattr(td, 'with_solvent', None) is not None or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires conventional spherical molecular response in vacuum')
    if host(mf.mo_occ).ndim == 2:
        no, nmo, tda = _utd.reference(td, allow_casida=allow_casida, scalar_ecp=scalar_ecp)
    else:
        mol, occ, no = _reference(mf, scalar_ecp=scalar_ecp)
        if (not isinstance(getattr(td, 'singlet', None), (bool, np.bool_))
                or (not excited and not td.singlet) or not np.all(occ[:no] == 2)):
            raise NotImplementedError('requires closed-shell singlet response with occupied MOs first')
        nmo, tda = len(occ), None
    if not np.isfinite(root_tol) or root_tol <= 0:
        raise ValueError('root_tol must be finite and positive')
    point = _origin(mol, origin, multipoles, semiclassical, angular_points)
    return no, nmo, point, tda


def _origin(mol, origin, multipoles, semiclassical, angular_points):
    """Validate shared optical options and return a Cartesian point in bohr."""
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
    return point


def _read_roots(roots, occupied, virtual, root_tol):
    mf = roots._scf
    c = mf.mo_coeff
    xp = array_module(c)
    if hasattr(roots, '_window'):
        ci, ca = roots._window.orbitals(c)
    else:
        ci, ca = c[:, occupied], c[:, virtual]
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

    # The two restricted spin channels are identical. PySCF normalizes a
    # single spin to 1/2. _read_active has already supplied one sqrt(2).
    ch = _utd.Channel(ci, ca, unit, np.sqrt(2.)*plus, np.sqrt(2.)*minus)
    return _utd.States((ch,), e, tda, err)


def _moments(mol, point, contract, multipoles):
    with mol.with_common_orig(point):
        d = contract(mol.intor_symmetric('int1e_r', comp=3), False)
    v = contract(-mol.intor('int1e_ipovlp', comp=3), True)
    tensors = None
    if multipoles:
        def moment(tag, rank, odd=False):
            ints = mol.intor(tag, comp=3**rank)
            if odd:
                ints = .5*(ints-ints.transpose(0, 2, 1))
            return contract(ints, odd).reshape((len(d),)+(3,)*rank)

        with mol.with_common_orig(point):
            tensors = (moment('int1e_rr', 2), moment('int1e_irp', 2, True),
                       moment('int1e_rrr', 3), moment('int1e_irrp', 3, True))
    return d, v, tensors


def _properties(mol, e, point, xp, contract, density, multipoles, semiclassical, angular_points,
                *, circular=False, adjusted_groups=None, parent_energy=None, ecp_path=None, ecp_grid=None):
    """Contract fixed AO operators once, even when two energies label each root."""
    d, v, tensors = _moments(mol, point, contract, multipoles)
    current = None
    nonlocal_current = ecp_path in ('center', 'straight')
    if nonlocal_current:
        from ._ecp_current import moments
        if semiclassical:
            from ._ecp_wave import Current
            current = Current(mol, ecp_path, contract, xp, ecp_grid)
        dv, da, db = moments(mol, point, ecp_path, multipoles or semiclassical,
                             record=current.record if semiclassical else None)
        extra = contract(dv, True)
        v = v+extra
        if multipoles:
            q, a, octupole, b = tensors
            a += contract(da.reshape(9, mol.nao, mol.nao), True).reshape(a.shape)
            b += contract(db.reshape(27, mol.nao, mol.nao), True).reshape(b.shape)
            tensors = q, a, octupole, b

    def evaluate(energy):
        out = _strengths(mol, energy, point, xp, d, v, tensors, density, semiclassical,
                         angular_points, circular, adjusted_groups, current)
        if nonlocal_current:
            out.update(velocity_ecp=extra, velocity_convention='nonlocal', ecp_path=ecp_path)
            if current is not None:
                out.update(ecp_grid=current.grid)
        elif ecp_path == 'canonical':
            out.update(velocity_convention='canonical', ecp_path=ecp_path)
        return out

    result = evaluate(e)
    if parent_energy is not None:
        result['parent'] = evaluate(parent_energy)
    return result


def _strengths(mol, e, point, xp, d, v, tensors, density, semiclassical, angular_points,
               circular, adjusted_groups, current):
    """Use the given frequency in every prefactor, adjusted origin and wave vector."""
    result = dict(energy=e, energy_ev=e*HARTREE2EV, dipole=d, velocity=v,
                  f_length=(2./3)*e*_dot(d, d), f_velocity=(2./3)*_dot(v, v)/e,
                  origin=point, backend='cpu' if xp is np else 'gpu')
    if tensors is not None:
        _expansion(result, *tensors, adjusted_groups=adjusted_groups)
    if semiclassical:
        wave = _plane_wave(mol, e, density, angular_points, xp, circular=circular, current=current)
        if circular:
            wave, df = wave
            result['df_semiclassical'] = df
            result['R_semiclassical'] = 3*df/(4*ALPHA*e)
            result['R_semiclassical_cgs'] = result['R_semiclassical']*AU2CGS_R
        result['f_semiclassical'] = wave
        result['angular_points'] = int(angular_points)
    if not all(np.isfinite(x).all() for x in result.values() if isinstance(x, np.ndarray)):
        raise RuntimeError('nonfinite transition moments or oscillator strengths')
    return result


def _pairs(e, initial):
    """Choose distinct upward lines and keep the original root labels."""
    # Preserve one-based root labels even when the solver returns unsorted roots.
    all_pairs = isinstance(initial, str) and initial == 'all'
    if all_pairs:
        order = np.argsort(e, kind='stable')
        i, j = (order[idx] for idx in np.triu_indices(len(e), 1))
    elif isinstance(initial, Integral) and not isinstance(initial, bool) and 1 <= initial <= len(e):
        start = int(initial)-1
        j = np.flatnonzero((e >= e[start]) & (np.arange(len(e)) != start))
        i = np.full_like(j, start)
    else:
        raise ValueError("initial must be a one-based excited root or 'all'")
    gap = e[j]-e[i]
    # The velocity-gauge formula divides by the transition frequency.
    keep = gap > 1e-8
    if not np.any(keep):
        raise ValueError('no higher excited state separated by more than 1e-8 Eh')
    skipped = np.column_stack((i[~keep], j[~keep]))+1
    idx = np.flatnonzero(keep)[np.argsort(gap[keep], kind='stable')]
    return i[idx], j[idx], skipped


def _excited(roots, states, initial, point, multipoles, semiclassical, angular_points,
             *, return_density=False, ecp_path=None, ecp_grid=None):
    """Spin-free <I|O|J> among orthonormal spin-conserving singles."""
    channels, e, tda, err = states
    if not tda:
        raise NotImplementedError("CIS/TDA roots required by default. For full "
                                  "X,Y roots use ops.transient with method='quadratic'.")
    i, j, skipped = _pairs(e, initial)
    all_pairs = isinstance(initial, str)
    start = i[0]
    xp = array_module(channels[0].ci)
    coeff = [xp.hstack((ch.ci, ch.ca)) for ch in channels]
    bra = xp.asarray(i) if all_pairs else 0
    ket = xp.asarray(j)

    def contract(integrals, odd):
        # Particle VV minus the transposed hole OO block. The reference
        # expectation value drops out between distinct orthogonal states.
        ao = xp.asarray(integrals)
        total = 0.
        for c, ch in zip(coeff, channels):
            left = ch.unit if all_pairs else ch.unit[start:start+1]
            m = _bilinear(left, ch.unit, c.T @ ao @ c, -1., xp)
            total = total + m[:, bra, ket].T
        return host(total)

    def density(n):
        total = 0.
        for ch in channels:
            x, y = ch.unit[i[n]], ch.unit[j[n]]
            total = total + ch.ca @ (x.T @ y) @ ch.ca.T - ch.ci @ (y @ x.T) @ ch.ci.T
        return total

    result = _properties(roots.mol, e[j]-e[i], point, xp, contract, density,
                         multipoles, semiclassical, angular_points, circular=semiclassical,
                         ecp_path=ecp_path, ecp_grid=ecp_grid)
    result.update(initial=i+1, final=j+1, skipped_pairs=skipped, root_energy=e,
                  root_residual=err, singlet=bool(roots.singlet) if len(channels) == 1 else None,
                  tda=True, method='cis')
    if return_density:
        result['transition_density'] = host(xp.stack([density(n).T for n in range(len(i))]))
    if len(channels) == 2:
        # Only the sum vanishes by orthogonality. Keep the two signed
        # contributions in the same phase convention as the moments.
        overlaps = []
        for ch in channels:
            x = ch.unit.reshape(len(e), -1)
            left = x if all_pairs else x[start:start+1]
            overlaps.append(host((left @ x.T)[bra, ket]))
        result['spin_overlap'] = np.column_stack(overlaps)
    return result


def _sticks(roots, states, point, multipoles, semiclassical, angular_points, *,
            transient=None, parent_energy=None, circular=False, ecp_path=None, ecp_grid=None):
    channels, e, tda, err = states
    xp = array_module(channels[0].ci)

    def contract(integrals, odd):
        ao = xp.asarray(integrals)
        total = 0.
        for ch in channels:
            amplitudes = ch.minus if odd else ch.plus
            op = ch.ci.T @ ao @ ch.ca
            total = total + amplitudes.reshape(len(e), -1) @ op.reshape(len(op), -1).T
        return host(total)

    def density(n):
        return sum(ch.ci @ ch.minus[n] @ ch.ca.T for ch in channels)

    result = _properties(roots.mol, e, point, xp, contract, density,
                         multipoles, semiclassical, angular_points,
                         parent_energy=parent_energy, circular=circular, ecp_path=ecp_path, ecp_grid=ecp_grid)
    weights = tuple(host((ch.unit**2).sum(axis=2)) for ch in channels)
    info = dict(donor_weight=weights[0] if len(channels) == 1 else weights,
                root_residual=err, tda=tda)
    if len(channels) == 2:
        info.update(spin_weight=np.column_stack([w.sum(axis=1) for w in weights]),
                    **_utd.spin_square(roots._scf, states))
    result.update(info)
    if parent_energy is not None:
        # Only host properties are copied, keeping the two records independent.
        from copy import deepcopy
        result['parent'] = deepcopy(dict(result['parent'], **info))
    if transient is not None:
        result['transient'] = _excited(roots, states, transient, point, multipoles,
                                       semiclassical, angular_points, ecp_path=ecp_path, ecp_grid=ecp_grid)
    return result


def _all_orbitals(td, no, nmo, utda, root_tol):
    if utda is not None:
        return _utd.read(td, utda, root_tol)
    from ._frozen_td import core_count
    if core_count(getattr(td, 'frozen', None), host(td._scf.mo_occ), no):
        raise NotImplementedError('use xas.analyze for a restricted orbital window')
    if array_module(td._scf.mo_coeff) is np:
        from pyscf.tdscf import rhf, rks
    else:
        from gpu4pyscf.tdscf import rhf, rks
    if isinstance(td, rks.CasidaTDDFT) or not isinstance(td, (rhf.TDA, rhf.TDHF)):
        raise NotImplementedError('use TDA or the full X,Y response operator')
    return _read_roots(td, slice(0, no), slice(no, nmo), root_tol)


def analyze(td, *, origin='mass', multipoles=True, semiclassical=False, angular_points=110,
            root_tol=1e-6, ecp_path=None, ecp_grid=None):
    """Analyze an existing all-orbital TDA or full X,Y response.

    Use restricted singlets or spin-conserving unrestricted roots. Alpha
    and beta transition amplitudes add coherently before squaring.

    Multipoles include both gauges of ECD, the squared magnetic dipole
    and electric quadrupole, a per-state adjusted origin and both
    second-order interference terms. Rotatory strengths are in atomic
    units and, with a _cgs suffix, in units of 1e-40 esu² cm².
    Only the complete velocity expansion has exact origin cancellation in
    a finite orbital basis. Set semiclassical=True for the unexpanded
    transverse plane-wave strength averaged on a Lebedev grid. Results
    are NumPy arrays in atomic units except for energy_ev and the
    dimensionless oscillator strengths. Plane waves also give the left-minus-right
    strength df_semiclassical, R_semiclassical and R_semiclassical_cgs.
    See docs/M3_OPS.md and docs/M3_OPS_ECD.md.

    For scalar ECPs choose ecp_path='center' or 'straight'. The velocity
    includes the nonlocal commutator. Multipoles include the moments of
    the same path current through second order in photon wave vector.
    With semiclassical=True the selected path is integrated at finite
    wavelength. The optional ecp_grid=(64, 302) specifies radial and
    angular quadrature about each ECP site, separate from angular_points
    for photon directions. The 'canonical' control omits nonlocal terms.
    """
    no, nmo, point, utda = _check(td, origin, root_tol, multipoles, semiclassical, angular_points,
                                  ecp_path=ecp_path, ecp_grid=ecp_grid)
    states = _all_orbitals(td, no, nmo, utda, root_tol)
    return _sticks(td, states, point, multipoles, semiclassical, angular_points,
                   circular=semiclassical, ecp_path=ecp_path, ecp_grid=ecp_grid)


def transient(td, initial=1, *, origin='mass', multipoles=False, semiclassical=False,
              angular_points=110, root_tol=1e-6, method='cis', pole_tol=1e-4,
              block_size=4096, return_density=False, ecp_path=None, ecp_grid=None):
    """Upward transitions from one excited root (one-based) or 'all'.

    The default method='cis' takes converged all-orbital CIS/TDA roots,
    either restricted roots of one multiplicity or spin-conserving UHF/UKS roots.
    For all-orbital full X,Y roots from RHF/RKS (one multiplicity)
    or UHF/UKS (spin-conserving) use
    method='quadratic' for the double residue or method='unrelaxed'
    for just its OO and VV blocks. Quadratic response requires a stable
    driven spectrum. It rejects gaps within pole_tol hartree of a
    singlet (restricted) or spin-conserving (unrestricted) pole.
    Accepted gaps closer than 1e-3 hartree trigger a warning.
    block_size controls third-order XC quadrature.
    See docs/M3_TD_ESA.md and docs/M3_UTD_ESA.md for pole risks.
    return_density includes the spin-summed AO matrix D with <I|O|J> = Tr(O D).
    For unrestricted roots, spin_overlap gives the alpha and beta
    contributions to the overlap of each pair of excited states. Full
    unrestricted response with return_density also includes the two
    spin_transition_density arrays in (spin, line, AO, AO) order.
    For unrestricted quadratic response, response_builder records
    'directional' or 'in-core'. The latter also returns matrix_residual,
    the error of both matrix actions against the spin potential.
    The returned initial and final indices are one-based, ordered by the
    energy gap. Gaps at most 1e-8 Eh are omitted and listed in skipped_pairs.
    Optional multipoles include length and velocity ECD strengths. For a
    core window pass transient=initial to xas.analyze instead.
    Scalar ECPs require an explicit ecp_path as in ops.analyze.
    The plane-wave result includes natural circular dichroism as in ops.analyze.
    """
    no, nmo, point, utda = _check(td, origin, root_tol, multipoles, semiclassical, angular_points,
                                  excited=True, allow_casida=method in ('quadratic', 'unrelaxed'),
                                  ecp_path=ecp_path, ecp_grid=ecp_grid)
    if not isinstance(return_density, (bool, np.bool_)):
        raise ValueError('return_density must be a boolean')
    if method not in ('cis', 'quadratic', 'unrelaxed'):
        raise ValueError("method must be 'cis', 'quadratic' or 'unrelaxed'")
    if method != 'cis':
        if utda is None:
            from . import _td_esa
            e = _td_esa.validate(td, no, nmo, pole_tol, block_size)
            i, j, skipped = _pairs(e, initial)
            dm, diagnostics = _td_esa.density(td, no, e, i, j, method, root_tol, pole_tol, block_size)
        else:
            if utda:
                raise NotImplementedError('requires full X,Y TDHF/TDDFT roots')
            from . import _utd_esa
            e, r = _utd_esa.validate(td, no, nmo, pole_tol, block_size)
            i, j, skipped = _pairs(e, initial)
            spin, diagnostics = _utd_esa.density(td, no, e, r, i, j, method, root_tol, pole_tol,
                                                 block_size)
            dm = spin.sum(axis=0)
            if return_density:
                diagnostics['spin_transition_density'] = host(spin)
        xp = array_module(dm)

        def contract(integrals, odd):
            return host(xp.einsum('xij,nji->nx', xp.asarray(integrals), dm))

        result = _properties(td.mol, e[j]-e[i], point, xp, contract, lambda n: dm[n].T,
                             multipoles, semiclassical, angular_points, circular=semiclassical,
                             ecp_path=ecp_path, ecp_grid=ecp_grid)
        result.update(initial=i+1, final=j+1, skipped_pairs=skipped, root_energy=e,
                      singlet=bool(td.singlet) if utda is None else None, tda=False,
                      method=method, **diagnostics)
        if return_density:
            result['transition_density'] = host(dm)
        return result
    states = _all_orbitals(td, no, nmo, utda, root_tol)
    return _excited(td, states, initial, point, multipoles, semiclassical, angular_points,
                    return_density=return_density, ecp_path=ecp_path, ecp_grid=ecp_grid)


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

"""Electric absorption of one coupled s+p+d occupation block.

Use raw coordinate moments from radial_moments or an actual orbital set.
Both spin-free and SOC calculations include every spin projection. See
docs/M4_AILFT_INTENSITIES.md for length-gauge, origin and fit conventions.
"""
from numbers import Integral, Real

import numpy as np

from . import _cas_xray_electric as electric
from . import ailft, ailft_shells as sh, ailft_three as three, ailft_three_soc as soc
from . import rocis_soc
from ._population import host, real_array
from .ecd import gauge_origin

spectrum = electric.spectrum


def _real(x, name):
    a = host(x)
    if a.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be real')
    return real_array(np, a, name)


def radial_moments(dipole, quadrupole=None):
    """Return (+r, +rr) in the real spherical s,p,d basis, origin at the atom.

    dipole maps 'sp' and 'pd' to signed radial integrals in bohr.
    quadrupole, if given, maps 'ss', 'pp', 'dd' and 'sd' to integrals
    in bohr squared. A rank k radial integral includes r**(k+2) dr.
    The radial phases must agree with the Hamiltonian. No radial scale
    or relative sign is inferred from Slater parameters.
    """
    xyz, w = ailft._angular_grid(2)
    y = {s: ailft._ylm(xyz, s.ell) for s in three.layout()}

    def build(data, keys, factors):
        if not isinstance(data, dict) or set(data) != set(keys):
            raise ValueError(f'give radial integrals for {keys}')
        values = _real([data[k] for k in keys], 'radial integrals')
        if values.shape != (len(keys),):
            raise ValueError('each radial integral must be a scalar')
        out = np.zeros((*factors.shape[1:], 9, 9))
        shells = dict(zip('spd', y))
        for (a, b), value in zip(keys, values):
            left, right = shells[a], shells[b]
            block = value*np.einsum('n...,ni,nj,n->...ij', factors, y[left], y[right], w)
            out[..., left.cut, right.cut] = block
            out[..., right.cut, left.cut] = block.swapaxes(-2, -1)
        return out

    r = build(dipole, ('sp', 'pd'), xyz)
    rr = None
    if quadrupole is not None:
        rr = build(quadrupole, ('ss', 'pp', 'dd', 'sd'), xyz[:, :, None]*xyz[:, None, :])
    return r, rr


def _moment(a, name, rank):
    x = _real(a, name)
    if x.shape != (3,)*rank+(9, 9) or not np.allclose(
            x, x.swapaxes(-2, -1), rtol=0., atol=1.e-10):
        raise ValueError(f'{name} needs symmetric 9x9 orbital matrices for each component')
    x = .5*(x + x.swapaxes(-2, -1))
    if rank == 2:
        if not np.allclose(x, x.swapaxes(0, 1), rtol=0., atol=1.e-10):
            raise ValueError('quadrupole must be Cartesian symmetric')
        x = .5*(x+x.swapaxes(0, 1))
    return x


def _point(origin):
    point = _real(origin, 'origin')
    if point.shape != (3,):
        raise ValueError('origin must be a real point in bohr')
    return point


def _basis(shells, blocks, nelec, spins, dense_limit, max_memory, quadrupole, pair):
    if len(blocks) != 1:
        raise ValueError('absorption requires one coupled occupation block')
    spins = sh._spins(shells, blocks, nelec, spins)
    n = sum(int(2*s+1)*sh._dimension(blocks[0], nelec, s) for s in spins)
    if (not isinstance(max_memory, Real) or isinstance(max_memory, bool)
            or not np.isfinite(max_memory) or max_memory <= 0):
        raise ValueError('max_memory must be finite and positive in MB')
    # Eigenvectors, full complex moments, up to n^2/4 sticks per table.
    # Include a second retained table for the comparison, and eigensolver
    # and moment workspace. This is a dense-array estimate, not an RSS cap.
    tables = (20 if quadrupole else 8)*(2 if pair else 1)
    mb = (tables+12)*16*n*n/1.e6
    if mb > max_memory:
        raise MemoryError(f'all-M dimension {n} needs about {mb:.1f} MB for absorption')
    return soc._basis(shells, blocks, nelec, spins, dense_limit, max_memory)[0]


def _scalar(parts, h, g, out, xp):
    """Add O(S) x I(2S+1), spin projections contiguous within each CSF."""
    start = 0
    for s, sec in parts.items():
        m = int(2*s+1)
        sl = slice(start, start+sec.size*m)
        out[sl, sl] += xp.kron(xp.asarray(sec.matrix(h, g)), xp.eye(m))
        start = sl.stop


def _solve(parts, h, g, op, xp):
    n = len(soc._states(parts))
    a = (xp.zeros((n, n), dtype=xp.complex128) if op is None
         else soc._reference(op, n, xp))
    _scalar(parts, h, g, a, xp)
    # The absolute core-shell energy can dwarf fine structure.
    offset = a.trace().real/n
    a[xp.diag_indices(n)] -= offset
    e, u = xp.linalg.eigh(a)
    residual = host(xp.linalg.norm(a @ u - u*e, axis=0))
    metric = float(abs(u.conj().T @ u-xp.eye(n)).max())
    if (not np.isfinite(residual).all() or residual.max() > 1.e-8
            or not np.isfinite(metric) or metric > 1.e-9):
        raise RuntimeError('inconsistent absorption eigenvectors or energies')
    return host(e+offset), u, residual, metric


def _moments(parts, shells, u, r, rr, fixed, xp):
    """Project one Cartesian component at a time. The electronic charge is -1."""
    zero = np.zeros((9,)*4)
    n = len(u)
    a = xp.zeros_like(u)
    occ = []
    for shell in shells:
        number = np.zeros((9, 9))
        number[shell.cut, shell.cut] = np.eye(shell.size)
        a.fill(0.)
        _scalar(parts, number, zero, a, xp)
        occ.append(host((u.conj()*(a @ u)).sum(axis=0).real))

    def project(components, diagonal):
        table = np.empty((len(components), n, n), dtype=complex)
        for i, op in enumerate(components):
            a.fill(0.)
            _scalar(parts, -op, zero, a, xp)
            table[i] = host(u.conj().T @ a @ u)
            if diagonal is not None:
                table[i, np.arange(n), np.arange(n)] += diagonal[i]
        return table

    out = dict(occupations=np.stack(occ, axis=1), dipoles=project(r, fixed[0]))
    if rr is not None:
        i, j = np.triu_indices(3)
        out['quadrupoles'] = electric._unpack(project(rr[i, j], fixed[1]), i, j)
    return out


def _evaluate(parts, shells, h, g, op, r, rr, origin, initial, temperature, xp,
              fixed=(None, None)):
    if (not isinstance(temperature, Real) or isinstance(temperature, bool)
            or not np.isfinite(temperature) or temperature < 0):
        raise ValueError('temperature must be finite and nonnegative in kelvin')
    if initial is None and temperature > 0:
        raise ValueError('specify the initial population window at finite temperature')
    if initial is not None and (not isinstance(initial, Integral)
                                or isinstance(initial, bool) or initial < 1):
        raise ValueError('initial must be a positive state count')
    e, u, residual, metric = _solve(parts, h, g, op, xp)
    ground = int(np.count_nonzero(e-e[0] < 1.e-10))
    count = ground if initial is None else int(initial)
    rocis_soc._populations(e, count, temperature)  # Check before the moment transforms.
    result = _moments(parts, shells, u, r, rr, fixed, xp)
    result.update(energies=e, states=soc._states(parts), vectors=host(u), origin=origin,
                  shells=tuple(s.label for s in shells), ground_degeneracy=ground,
                  root_residual=residual, metric_error=metric)
    rocis_soc._sticks(result, count, temperature)
    i = result['initial']
    electric.lines(result, result, i, result['final'], result['populations'][i])
    return result


def absorption(h1, h2, nelec, dipole, *, quadrupole=None, z=None,
               labels=three.LABELS, spins=None, limits=None, core_holes=None,
               initial=None, temperature=0., origin=(0., 0., 0.), backend='cpu',
               dense_limit=2000, max_memory=2000):
    """Absorption within one s+p+d block, with or without a supplied SOC operator.

    h1, h2 are real one- and two-electron integrals in hartree. z is the
    real antisymmetric part in H_SO = i z.s as in ailft_three_soc.spinor.
    dipole and quadrupole are raw +r and +rr matrices, shapes (3,9,9)
    and (3,3,9,9), in atomic units. origin records the point in bohr
    already used to compute those integrals. No translation is applied.
    Returned moments count active electrons only.

    initial counts individual low-energy states including M. They absorb
    into all states above this window. The default is a uniform mixture of
    the lowest degenerate level at 0 K. Set initial for Boltzmann weights
    in a larger window. A split level at the boundary is rejected.
    energies are absolute active-space eigenvalues in hartree. Line gaps
    are energy and energy_ev. f_length is the weighted E1 strength.
    max_memory limits estimated dense arrays in MB. All outputs are on CPU.
    """
    xp = three._backend(backend)
    shells = three.layout(labels)
    blocks, _ = three._blocks(shells, nelec, limits, core_holes)
    r = _moment(dipole, 'dipole', 1)
    rr = None if quadrupole is None else _moment(quadrupole, 'quadrupole', 2)
    point = _point(origin)
    h, g = three._one(h1), three._two(h2)
    parts = _basis(shells, blocks, nelec, spins, dense_limit, max_memory, rr is not None, False)
    op = None if z is None else soc._lift(parts, [soc._reduced(z)], xp)[0]
    return _evaluate(parts, shells, h, g, op, r, rr, point, initial, temperature, xp)


def model(v, slater, zeta, nelec, dipole, *, labels=three.LABELS, **kwargs):
    """As absorption, using V, Slater and optional SOC constants in hartree."""
    labels = tuple(labels)
    h, g = three.model_integrals(v, slater, labels)
    z = None if zeta is None else soc.model_integrals(zeta, labels)
    return absorption(h, g, nelec, dipole, labels=labels, z=z, **kwargs)


def _project(mol, field, point, quadrupole):
    if hasattr(mol, 'lattice_vectors') or mol.has_ecp():
        raise NotImplementedError('use an all-electron molecule')
    core, active = field.core, field.active
    coeff = np.hstack([core, active])
    if (mol.nelectron != field.casci.nelec+2*core.shape[1] or coeff.shape[0] != mol.nao
            or not np.allclose(coeff.T @ mol.intor_symmetric('int1e_ovlp') @ coeff,
                               np.eye(coeff.shape[1]), atol=1.e-8, rtol=0.)):
        raise ValueError('use the molecule and orthonormal orbitals of the three-shell fit')
    xyz = mol.atom_coords()-point
    charges = mol.atom_charges()

    def inactive(op):
        return 2*np.einsum('xij,ik,jk->x', op, core, core, optimize=True)

    rr = fixed_q = None
    with mol.with_common_orig(point):
        dip = mol.intor_symmetric('int1e_r', comp=3)
        r = active.T @ dip @ active
        fixed_d = charges @ xyz-inactive(dip)
        if quadrupole:
            i, j = np.triu_indices(3)
            quad = mol.intor('int1e_rr', comp=9)[3*i+j]
            rr = electric._unpack(active.T @ quad @ active, i, j)
            fixed_q = charges @ (xyz[:, i]*xyz[:, j])-inactive(quad)
    return r, rr, (fixed_d, fixed_q)


def molecular(mol, field, *, origin='charge', quadrupole=True, initial=None,
              temperature=0., backend='cpu', dense_limit=2000, max_memory=2000):
    """Compare reference and fitted absorption in the *same* ThreeShell orbitals.

    Supply the molecule and the output of ailft_three.three_shell. The
    same AO moments, spins and occupation restrictions are used for both
    Hamiltonians. If the field has SOC, include its reference and fitted
    many-electron SOC matrices. The constant inactive and nuclear moments
    are included. Energies exclude the common field.ecore. origin accepts
    'charge', 'mass' or a point in bohr. Returns a dict keyed by
    'reference' and 'fitted'. See absorption for the population convention.
    """
    if not isinstance(field, three.ThreeShell):
        raise ValueError('expected a ThreeShell fit')
    if not isinstance(quadrupole, (bool, np.bool_)):
        raise ValueError('quadrupole must be boolean')
    xp = three._backend(backend)
    point = (_point(gauge_origin(mol, origin)) if origin is None or isinstance(origin, str)
             else _point(origin))
    f = field.casci
    parts = _basis(f.shells, f.blocks, f.nelec, tuple(f.dimensions),
                   dense_limit, max_memory, quadrupole, True)
    ref = fit = None
    if field.soc is not None:
        block, = field.soc.blocks
        if block.states != soc._states(parts):
            raise ValueError('SOC and spin-free CSF orders disagree')
        ref, fit = block.reference, block.fitted
    r, rr, fixed = _project(mol, field, point, quadrupole)

    def run(h, g, op):
        return _evaluate(parts, f.shells, h, g, op, r, rr, point, initial, temperature, xp, fixed)

    return dict(reference=run(field.h1, field.h2, ref),
                fitted=run(*f.representative_integrals(), fit))


def polarized(result, direction, polarization=None):
    """Fixed-sample strengths with the cas_xray.polarized convention.

    Preserve level metadata for group_lines. The coherent electric sum
    includes E1/E2 interference for the given beam.
    """
    out = electric.polarized(result, direction, polarization)
    for name in ('energies', 'occupations', 'shells'):
        out[name] = result[name]
    return out


def group_lines(result, *, tol_ev=1.e-8):
    """Sum each weighted strength between independently grouped multiplets.

    Also report the average initial and final (s,p,d) electron counts.
    Adjacent energy gaps up to tol_ev join levels within each window.
    """
    out = rocis_soc.group_lines(result, tol_ev=tol_ev)
    for k in ('f_quadrupole_length', 'f_interference_length', 'f_electric_length'):
        if k in result:
            table = dict(result, f_length=result[k])
            out[k] = rocis_soc.group_lines(table, tol_ev=tol_ev)['f_length']
    acc = np.vstack((np.zeros(3), np.cumsum(result['occupations'], axis=0)))
    for k in ('initial', 'final'):
        i, j = out[k], out[k+'_last']+1
        out[k+'_occupations'] = (acc[j]-acc[i])/(j-i)[:, None]
    return out

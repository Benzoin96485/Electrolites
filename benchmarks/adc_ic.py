"""Determinant and oscillator controls for the local EE-ADC(2) label model.

    python -m benchmarks.adc_ic
    python -m benchmarks.adc_ic --gpu
    python -m benchmarks.adc_ic --double-zeta [--gpu]
    python -m benchmarks.adc_ic --wave [--direct] [--gpu]
"""
import argparse
from itertools import combinations
import json

import numpy as np
from pyscf import gto
from scipy.linalg import block_diag, polar

from electrolites import adc_ee, adc_ic, nonradiative
from . import adc_degenerate, adc_df, radc_grad, uadc_grad
from .uadc_xas import _bits, _excite


def _labels(mf, frozen):
    """Active spin orbitals and Slater determinant rows as in uadc_xas."""
    groups = [[p for p, v in enumerate(mf.mo_occ[s]) if v == occ and p not in frozen[s]]
              for occ in (1, 0) for s in range(2)]
    o, q, v, w = map(len, groups)
    n = o+q
    spin = [0]*o+[1]*q+[0]*v+[1]*w
    rows = []
    for rank in (1, 2):
        for holes in combinations(range(n), rank):
            for particles in combinations(range(n, len(spin)), rank):
                if [spin[i] for i in holes] == [spin[a] for a in particles]:
                    det, sign = _excite((1 << n)-1, holes, particles)
                    rows.append((holes, particles, sign, list(_bits(det))))
    return groups, rows


def _lift(adc, roots, groups, rows):
    """Read raw central eigenvectors as explicit spin-determinant coefficients."""
    o, q, v, w = map(len, groups)
    n = o+q
    x = adc.U[:, roots]
    singlet = adc._scf.mo_occ.ndim == 1
    if singlet:
        x = x/np.sqrt(2.)
        t = x[o*v:].reshape(o, o, v, v, -1)

    def address(i, j, a, b):
        if singlet:
            if i < o <= j:
                return t[i, j-o, a, b-v]
            r, s, u, z = i % o, j % o, a % v, b % v
            return t[r, s, u, z]-t[r, s, z, u]
        k = o*v+q*w

        def triangular(i, j):
            return j*(j-1)//2+i

        if j < o:
            return x[k+triangular(i, j)*triangular(0, v)+triangular(a, b)]
        k += triangular(0, o)*triangular(0, v)
        if i < o:
            return x[k+((i*q+j-o)*v+a)*w+b-v]
        k += o*q*v*w
        return x[k+triangular(i-o, j-o)*triangular(0, w)+triangular(a-v, b-v)]

    coeff = []
    for h, p, sign, _ in rows:
        i, a = h[0], p[0]-n
        if len(h) == 2:
            value = address(i, h[1], a, p[1]-n)
        elif i < o:
            value = x[i*v+a]
        else:
            value = x[(0 if singlet else o*v)+(i-o)*w+a-v]
        coeff.append(sign*value)
    return polar(np.asarray(coeff))[0]


def _minors(c, d, metric, groups, rows):
    """Overlap of complete Slater determinants under block-diagonal MO rotations."""
    blocks = []
    for k, ids in enumerate(groups):
        a, b = c[k % 2][:, ids], d[k % 2][:, ids]
        blocks.append(polar(a.T @ metric @ b)[0])
    q = block_diag(*blocks)
    phase = np.linalg.det(blocks[0])*np.linalg.det(blocks[1])
    occ = np.asarray([row[-1] for row in rows])
    overlap = np.array([np.linalg.det(q[i[:, None], occ[:, None, :]]) for i in occ])
    return phase*overlap


def independent(adc, roots, direction, *, step=3.e-5):
    """Displaced full Slater-Condon effective matrices at fixed transported coefficients.

    Use independent SCF refinement and a dense AO Coulomb metric solve,
    with direct fermion phases, Pauli blocking and triples elimination.
    No displaced ADC solver, root matching or production derivative code.
    """
    original = adc._scf
    mf = original.to_uhf()
    masks = np.atleast_2d(adc.get_frozen_mask())
    frozen = tuple(tuple(np.flatnonzero(~m)) for m in masks)
    if len(frozen) == 1:
        frozen *= 2
    groups, rows = _labels(mf, frozen)
    u = _lift(adc, roots, groups, rows)
    jk = getattr(original, 'with_df', None) is not None
    fit = adc.with_df is not None
    mol = mf.mol
    module = uadc_grad if mol.spin else radc_grad
    derivative = np.zeros((2, len(roots), len(roots)))
    for sign in (0, 1, -1):
        if sign:
            p = mol.set_geom_(mol.atom_coords()+sign*step*direction, unit='Bohr', inplace=False)
            ref = adc_degenerate._refine(module.reference(p, jk=jk)[0]).to_uhf()
        else:
            ref, p = mf, mol
        data = adc_df.independent(ref, adc_df.ao_fit(p) if fit else None, 'ee', frozen, nroots=1)
        if not sign:
            residual = float(abs(data.matrix @ u-u*adc.E[list(roots)]).max())
            np.testing.assert_allclose(data.mp2, adc.e_corr, atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(residual, 0., atol=2.e-8)
            continue
        for k, metric in enumerate((.5*(mf.get_ovlp()+ref.get_ovlp()),
                                    gto.intor_cross('int1e_ovlp', mol, p))):
            projected = _minors(mf.mo_coeff, ref.mo_coeff, metric, groups, rows).T @ u
            np.testing.assert_allclose(projected.T @ projected, np.eye(len(roots)), atol=1.e-12)
            matrix = projected.T @ data.matrix @ projected
            matrix += np.eye(len(roots))*(ref.e_tot+data.mp2)
            derivative[k] += sign*matrix/(2*step)
    return derivative, residual



def case(name, *, fit=False, jk=False, gpu=False):
    if name == 'LiH':
        mol = gto.M(atom='Li 0 0 0; H 0 0 1.527216', basis='sto-3g', verbose=0)
    elif name in ('NH3', 'CH3'):
        mol = adc_degenerate.molecule(name)
    elif name == 'NH2':
        mol = uadc_grad.radical()
    elif name in ('H2O', 'H2O-T'):
        mol = radc_grad.water()
    else:
        raise ValueError(name)
    frozen = {'CH3': ((0, 1), (0, 1)), 'NH3': (0, 1), 'H2O-T': (0,),
              'NH2': ((0, 6), (0, 1))}.get(name)
    module = uadc_grad if mol.spin else radc_grad
    mf = adc_degenerate._refine(module.reference(mol, jk=jk)[0])
    adc = adc_ee.solve(mf, 6, gpu=gpu, frozen=frozen, triplet=name == 'H2O-T',
                       auxbasis=adc_df.RI if fit else None)
    return adc, (3, 4) if name == 'LiH' else (0, 1, 2)


def check(name, **options):
    """Both AO gauges on exactly the same central roots."""
    adc, roots = case(name, **options)
    vector = adc_degenerate.probe(adc.mol)[0]
    expected, residual = independent(adc, roots, vector)
    for reference, etf in zip(expected, (True, False)):
        block = adc_ic.blocks(adc, roots, etf=etf)
        gradient = block['gradient_matrix']
        actual = np.einsum('ijax,ax->ij', gradient, vector)
        error = float(abs(actual-reference).max())
        translation = float(abs(gradient.sum(axis=2)).max())
        assert error < 2.e-8 and (not etf or translation < 1.e-8)
        yield dict(name=name, **options, roots=roots, etf=etf, error=error,
                   determinant_residual=residual, translation=translation,
                   doubles=(1.-block['singles_weight']).tolist(),
                   commutator_residual=block['orbital_residual'])


def exponential(model, initial):
    """Independent sparse oscillator Hamiltonian and exponential action."""
    from scipy import constants, sparse
    from scipy.sparse.linalg import expm_multiply
    from functools import reduce

    t = model['time_fs']
    np.testing.assert_allclose(t, np.linspace(t[0], t[-1], len(t)))
    levels = model['levels']
    h = model['hamiltonian']
    n = len(h)
    block = sparse.kron(h, sparse.eye(np.prod(levels)), format='csr')
    for k, size in enumerate(levels):
        ops = [sparse.eye(q) for q in levels]
        ops[k] = sparse.diags(np.sqrt(np.arange(1, size)), offsets=1)
        a = reduce(sparse.kron, ops).tocsr()
        block += sparse.kron(model['slopes'][:, :, k], (a+a.T)/np.sqrt(2.))
        block += sparse.kron(np.eye(n)*model['frequency'][k], a.T @ a)
    ket = np.zeros((n, np.prod(levels)), dtype=complex)
    ket[:, 0] = initial
    hz = constants.h*constants.c*1.e-13/constants.hbar
    result = expm_multiply(-1j*hz*block, ket.ravel(), start=t[0], stop=t[-1], num=len(t))
    result = result.reshape(len(t), n, -1)
    return result @ result.conj().swapaxes(1, 2)



def _formaldehyde(x):
    length, radius, height = x
    return gto.M(atom=[('C', (0., 0., 0.)), ('O', (0., 0., -length)),
                       ('H', (radius, 0., height)), ('H', (-radius, 0., height))],
                 basis='sto-3g', verbose=0)


def _mp2(mol, fit, *, refine=False):
    """RHF and explicit spatial MP2 energy with an independent fitted AO tensor."""
    mf = radc_grad.reference(mol, jk=fit)[0]
    if refine:
        mf = adc_degenerate._refine(mf)
    n = mol.nelec[0]
    i, a = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
    eri = adc_df.ao_fit(mol) if fit else mol.intor('int2e', aosym='s1')
    g = np.einsum('pqrs,pi,qa,rj,sb->ijab', eri, i, a, i, a, optimize=True)
    gap = mf.mo_energy[:n, None]-mf.mo_energy[n:]
    t = g/(gap[:, None, :, None]+gap[None, :, None, :])
    return float(mf.e_tot+(t*(2*g-g.swapaxes(2, 3))).sum())


def _minimum(fit):
    """Three symmetry-unique coordinates in angstrom, energy differences only."""
    from scipy.optimize import root

    def gradient(x):
        h = 5.e-5
        return np.array([(_mp2(_formaldehyde(x+v), fit)-_mp2(_formaldehyde(x-v), fit))/(2*h)
                         for v in h*np.eye(3)])

    opt = root(gradient, [1.2, .94, .53], options={'eps': 1.e-8, 'xtol': 2.e-8})
    if np.max(abs(opt.fun)) > 2.e-7:
        raise RuntimeError('stationary structure failed')
    return _formaldehyde(opt.x)


def _curvature(mol, hessian, fit):
    u = adc_degenerate.probe(mol)[0]
    h = .006

    def energy(t):
        return _mp2(mol.set_geom_(mol.atom_coords()+t*u, unit='Bohr', inplace=False),
                    fit, refine=True)

    estimate = (-energy(2*h)+16*energy(h)-30*energy(0.)+16*energy(-h)-energy(-2*h))/(12*h*h)
    actual = np.einsum('abxy,ax,by', hessian, u, u)
    return float(abs(estimate-actual))


def double_zeta(name, gpu):
    """One directional four-point control with a frozen core and both fits."""
    radical = name == 'NH2'
    symbol = 'N' if radical else 'O'
    mol = gto.M(atom=symbol+' 0 0 0; H 0 .75 .49; H 0 -.8 .52',
                spin=int(radical), basis='cc-pvdz', verbose=0)
    mf = (uadc_grad if radical else radc_grad).reference(mol, jk=True)[0]
    a = adc_ee.solve(mf, 5, frozen=1, auxbasis=adc_df.RI, gpu=gpu)
    roots = (0, 1, 2)
    g = adc_ic.blocks(a, roots)
    direction = adc_degenerate.probe(mol)[0]
    scan = adc_ic.stencil(a, roots, direction, step=.0005, order=4)
    expected = np.einsum('ijax,ax->ij', g['gradient_matrix'], direction)
    err = float(abs(scan['directional_matrix'][:, :, 0]-expected).max())
    assert err < 1.e-7
    return dict(name=name, basis='cc-pvdz', gpu=gpu, error=err,
                doubles=(1.-g['singles_weight']).tolist(), leakage=scan['max_leakage'])



def _propagate(model, levels, times, initial, backend):
    return nonradiative.ic_dynamics(model['frequency'], times, hamiltonian=model['hamiltonian'],
                                    slopes=model['slopes'], levels=levels, initial=initial,
                                    backend=backend)


def _forbidden(slopes):
    quantum = np.array([1, 2, 0])
    flip = np.array([2, 1, 0, 0, 0, 1])
    allowed = (quantum[:, None] ^ quantum[None, :])[:, :, None] == flip
    return float(abs(slopes[~allowed]).max())


def _symmetric_modes(mol, model):
    """Independent C2v modes for the parity reference only.

    Finite differences amplify noise in symmetry-forbidden Hessian
    elements. Measure it before imposing the two exact reflections,
    then project rigid motions directly by a mass-weighted null space.
    Keep the electronic gradients and the production propagation intact.
    """
    from pyscf.data import nist
    from scipy.linalg import null_space

    h = model['stencil']['reference_hessian'].transpose(0, 2, 1, 3).reshape(12, 12)
    projected = np.zeros_like(h)
    for x in (1, -1):
        perm = np.eye(4)[[0, 1, 3, 2]] if x < 0 else np.eye(4)
        for y in (1, -1):
            action = np.kron(perm, np.diag([x, y, 1]))
            projected += .25*action.T @ h @ action
    mass = model['mass']
    xyz = mol.atom_coords()
    xyz -= np.average(xyz, axis=0, weights=mass)
    translations = np.broadcast_to(np.eye(3)[:, None, :], (3, 4, 3))
    rotations = np.cross(translations, xyz)
    ext = np.concatenate((translations, rotations))*np.sqrt(mass[:, None])
    q = null_space(ext.reshape(6, 12))/np.sqrt(np.repeat(mass, 3)[:, None])
    w, v = np.linalg.eigh(q.T @ projected @ q)
    modes = (q @ v).T.reshape(6, 4, 3)
    omega = np.sqrt(w/nist.AMU2AU)
    freq = omega*nist.HARTREE2WAVENUMBER
    slope = np.einsum('max,ijax->ijm', modes, model['gradient_matrix'])
    slope *= nist.HARTREE2WAVENUMBER/np.sqrt(nist.AMU2AU*omega)
    check = dict(hessian_symmetry_error=float(abs(h-projected).max()),
                 frequency_error=float(abs(freq-model['frequency']).max()),
                 raw_forbidden_slope=_forbidden(model['slopes']),
                 forbidden_slope=_forbidden(slope))
    return dict(hamiltonian=model['hamiltonian'], frequency=freq, slopes=slope), check


def _parity(model, levels):
    """H2CO at C2v, vacuum on root 4. Two independent conserved parities.

    Mode 0 flips 3 <-> 4. Modes 1 and 5 flip 2 <-> 4. Modes 2, 3
    and 4 act diagonally. Check the forbidden slopes, then enumerate
    only the reachable oscillator states and their unique electronic
    partners. The reduced electronic density in this sector is diagonal.
    """
    from scipy import constants, sparse
    from scipy.sparse.linalg import expm_multiply

    g = model['slopes']
    z = np.indices(levels).reshape(6, -1)
    label = np.array([2, 0, 1, -1])[(z[1]+z[5]) % 2+2*(z[0] % 2)]
    use = np.flatnonzero(label >= 0)
    state = label[use]
    lookup = np.full(len(label), -1)
    lookup[use] = np.arange(len(use))
    diagonal = model['frequency'] @ z[:, use]+model['hamiltonian'].diagonal()[state]
    h = sparse.diags(diagonal, format='csr')
    for m in range(len(levels)):
        high = np.flatnonzero(z[m, use])
        low = lookup[use[high]-np.prod(levels[m+1:], dtype=int)]
        high, low = high[low >= 0], low[low >= 0]
        value = np.sqrt(z[m, use[high]]/2.)*g[state[high], state[low], m]
        part = sparse.csr_matrix((value, (high, low)), shape=h.shape)
        h += part+part.T
    ket = np.zeros(len(state))
    ket[0] = 1.
    t = model['time_fs']
    action = -1j*(constants.h*constants.c*1.e-13/constants.hbar)*h
    psi = expm_multiply(action, ket, start=t[0], stop=t[-1], num=len(t))
    populations = np.column_stack([(abs(psi[:, state == k])**2).sum(axis=1) for k in range(3)])
    return populations, len(state)


def wave(gpu, fit):
    """Three singlets and all six modes at an independently optimized MP2 minimum."""
    mol = _minimum(fit)
    mf = radc_grad.reference(mol, jk=fit)[0]
    aux = adc_df.RI if fit else None
    roots = (2, 3, 4)
    a = adc_ee.solve(mf, 7, gpu=gpu, auxbasis=aux)
    model = adc_ic.lvc(a, roots, step=.001, order=4)
    hessian = model['stencil']['reference_hessian']
    g = float(abs(model['reference_gradient']).max())
    err = _curvature(mol, hessian, fit)
    assert g < 2.e-7 and err < 2.e-8 and model['stencil_error'] < 3.e-8
    if gpu:
        ref = adc_ee.solve(mf, 7, auxbasis=aux)
        rot = adc_ic.transport(a, ref, roots)['rotation']
        control = adc_ic.lvc(ref, roots, hessian=hessian)
    else:
        control, rot = model, np.eye(len(roots))
    expected = np.einsum('ki,lj,klax->ijax', rot, rot, control['gradient_matrix'])
    delta = float(abs(model['gradient_matrix']-expected).max())
    assert delta < 2.e-8
    symmetric, check = _symmetric_modes(mol, model)
    backend = 'gpu' if gpu else 'cpu'
    yield dict(name='H2CO', backend=backend, fit=fit, roots=roots, gradient=g,
               geometry=mol.atom_coords(unit='Angstrom').tolist(),
               frequency=model['frequency'].tolist(), doubles=(1.-model['singles_weight']).tolist(),
               residual=model['root_residual'], cartesian_difference=model['stencil_error'],
               min_orbital_overlap=model['stencil']['min_orbital_overlap'],
               energy_curvature_error=err, leakage=model['stencil']['max_leakage'],
               cpu_gradient_error=delta, **check)
    assert check['hessian_symmetry_error'] < 2.e-7 and check['frequency_error'] < .001
    assert check['forbidden_slope'] < 1.e-4
    initial = np.array([0., 0., 1.])
    times = np.linspace(0., 1., 6)
    last = None
    # Mode 4 has by far the largest diagonal slope on the initial state.
    largest = (5, 6, 8, 8, 21, 8)
    for levels in (3, 4, 6, (3, 4, 5, 5, 12, 5), (4, 5, 6, 6, 16, 6),
                   (5, 6, 7, 7, 20, 7), largest):
        result = _propagate(model, levels, times, initial, backend)
        density = result['electronic_density']
        row = dict(name='H2CO', backend=backend, fit=fit, levels=levels,
                   time_fs=float(times[-1]), population=result['population'][-1].tolist(),
                   norm_error=result['max_norm_error'], dimension=result['dimension'],
                   edge=float(result['boundary_population'].max()),
                   boundary=result['boundary_population'].max(axis=0).tolist())
        if gpu:
            cpu = _propagate(control, levels, times, rot @ initial, 'cpu')
            row['cpu_density_error'] = float(abs(density-rot.T @ cpu['electronic_density'] @ rot).max())
            assert row['cpu_density_error'] < 2.e-8
        if isinstance(levels, int) and levels <= 4:
            row['exponential_error'] = float(abs(density-exponential(result, initial)).max())
            assert row['exponential_error'] < 3.e-10
        if last is not None:
            row['basis_difference'] = float(abs(density-last).max())
        if levels == largest:
            symmetric['time_fs'] = times
            parity, dim = _parity(symmetric, levels)
            row['parity_dimension'] = dim
            row['parity_error'] = float(abs(result['population']-parity).max())
            assert row['parity_error'] < 1.e-8
            extended, dim = _parity(symmetric, (6, 7, 10, 11, 24, 10))
            row['extended_dimension'] = dim
            row['extended_difference'] = float(abs(extended-parity).max())
            assert row['extended_difference'] < 1.e-6
        yield row
        last = density


def controls(args):
    if args.wave:
        yield from wave(args.gpu, not args.direct)
    elif args.double_zeta:
        for name in ('H2O', 'NH2'):
            yield double_zeta(name, args.gpu)
    else:
        for name in ('LiH', 'H2O', 'H2O-T', 'NH2', 'NH3', 'CH3'):
            for fit in (False, True):
                yield from check(name, fit=fit, jk=name in ('H2O', 'NH2', 'CH3'), gpu=args.gpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--wave', action='store_true')
    group.add_argument('--double-zeta', action='store_true')
    parser.add_argument('--direct', action='store_true', help='conventional H2CO benchmark')
    args = parser.parse_args()
    if args.direct and not args.wave:
        parser.error('--direct requires --wave')
    for row in controls(args):
        print(json.dumps(row, allow_nan=False), flush=True)

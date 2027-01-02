"""Independent controls for velocity-gauge two-photon circular dichroism.

python -m benchmarks.adc_tpcd
python -m benchmarks.adc_tpcd --table
python -m benchmarks.adc_tpcd --full
python -m benchmarks.adc_tpcd --grid
python -m benchmarks.adc_tpcd --author
python -m benchmarks.adc_tpcd --author-large
python -m benchmarks.adc_tpcd --inspect-import
python -m benchmarks.adc_tpcd --paper-settings
python -m benchmarks.adc_tpcd --length-settings
"""
import argparse
from contextlib import nullcontext
from itertools import product
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import BOHR, HARTREE2EV

from electrolites import adc_ee, adc_ops, adc_tpcd as tp, adc_two_photon as tpa
from . import adc_df, adc_hyperpolarizability as beta, adc_polarizability as ap
from . import radc_cvs, uadc_xas
from .adc_polarizability import _max

PER = 'O 0 0 0; O 1.48 0 0; H -.316648 0 .895675; H 1.796648 .775678 -.447838'
# Table S1 of Papapostolou et al., indexed by f, not by printed row.
TABLE = np.array([
    [5.36, .0047, .0291, 25.3, 20.9],
    [6.42, .0071, .0437, 1174.1, 92.7],
    [6.70, .0151, -.0407, 23.1, 33.1],
    [7.50, .0176, -.0664, 947.2, 67.6],
    [7.74, .0012, .0134, 472.0, 7.6],
    [8.83, .0260, -.0004, 84.5, -52.1],
    [9.32, .1351, .0214, 142.8, 73.6],
    [9.62, .0057, -.0019, 472.5, 271.4],
])


def peroxide(large=False):
    return radc_cvs.reference(PER, 'aug-cc-pvdz' if large else 'sto-3g')


def inspect_import():
    """Diagnose the unmodified adcc/PySCF AO quadrupole interface."""
    adcc, _ = ap.author_modules()
    from adcc.backends.pyscf import PyScfOperatorIntegralProvider
    mf = peroxide(True)
    op = PyScfOperatorIntegralProvider(mf)
    raw = np.asarray(op.electric_quadrupole_velocity('mass_center'))
    symmetric = (raw+raw.swapaxes(-2, -1))/2.
    problem = None
    ref = ap.author_matrix(mf, adcc).reference_state
    try:
        ref.operators.electric_quadrupole_velocity('mass_center')
    except RuntimeError as exc:
        if 'Asymmetry in block' not in str(exc):
            raise
        problem = str(exc).splitlines()[-1]
    return dict(adcc=adcc.__version__, symmetric=_max(symmetric), import_error=problem)


def original(mf, large, *, project=False, indices=None, tol=1.e-8, defaults=False):
    """Evaluate the authors' three symbolic expressions on common orbitals.

    project only extracts the skew AO part of the adcc input operator.
    All ISR response and transition contractions are evaluated externally.
    """
    adcc, respondo, rf = beta._package()
    from adcc.backends.pyscf import PyScfOperatorIntegralProvider as Provider
    from responsefun import symbols_and_labels as s
    from responsefun.misc import epsilon

    raw = Provider.electric_quadrupole_velocity

    def odd(provider, gauge_origin='origin'):
        return tuple((q-q.T)*.5 for q in raw(provider, gauge_origin))

    context = patch.object(Provider, 'electric_quadrupole_velocity', odd)
    with context if project else nullcontext():
        n = 8 if large else 2
        if defaults:
            state = adcc.run_adc(mf, method='adc2', n_singlets=n, output=None)
        else:
            state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=n,
                                 conv_tol=1.e-7 if large else 1.e-10, output=None)
        assert state.converged
        energies = state.excitation_energy_uncorrected.copy()
        for root in range(n) if indices is None else indices:
            def response(last, first):
                left = rf.TransitionMoment(s.f, last, s.n, shifted=True)
                right = rf.TransitionMoment(s.n, first, s.O)
                return rf.evaluate_property_isr(
                    state, left*right/(s.w_n-s.w_a), [s.n], excluded_states=s.O,
                    excited_state=root, freqs_in=[(s.w_a, s.w_f/2), (s.w_b, s.w_f/2)],
                    perm_pairs=[(last, s.w_b), (first, s.w_a)],
                    gauge_origin='mass_center', conv_tol=tol, max_iter=160)

            m = response(s.m_b, s.mup_a)
            p = response(s.mup_b, s.mup_a)
            q = np.einsum('bcd,acd->ab', epsilon, response(s.mup_c, s.qp_ab))
            versions = dict(adcc=adcc.__version__, responsefun=rf.__version__,
                            respondo=respondo.__version__, projected=project)
            yield root, energies, p, m, q, versions


def _solve(mf, n, gpu):
    return adc_ee.solve(mf, n, gpu=gpu, solver='davidson' if n == 8 else 'auto')


def _signed(actual, reference):
    # One arbitrary eigenvector phase for the whole data set per state.
    a, b = (np.concatenate(row, axis=1) for row in (actual, reference))
    distance = np.minimum(abs(a-b).max(axis=(1, 2)), abs(a+b).max(axis=(1, 2)))
    return _max(distance)


def _rotation(energies, root, p, m, q):
    return (6.*np.vdot(m, p)+np.vdot(q, p)-2.*np.trace(m)*np.trace(p))/(energies[root]/2.)**3


def paper_settings():
    """Probe Table S1 state 6 with the looser defaults in SI Fig. S1."""
    from pyscf import gto, scf
    for defaults in (False, True):
        mf = (scf.RHF(gto.M(atom=PER, basis='aug-cc-pvdz', verbose=0)).run()
              if defaults else peroxide(True))
        assert mf.converged
        rows = original(mf, True, project=True, indices=[5], tol=1.e-4, defaults=defaults)
        for i, energy, p, m, q, versions in rows:
            yield dict(root=i, defaults=defaults, energy=energy[i], response_tol=1.e-4,
                       reference=_rotation(energy, i, p, m, q), **versions)


def length_settings():
    """Independently test the Table S1 circular TPA normalization and tolerance."""
    adcc, _, rf = beta._package()
    from responsefun import symbols_and_labels as s
    mf = peroxide(True)
    state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=8, conv_tol=1.e-7,
                         output=None)
    assert state.converged
    left = rf.TransitionMoment(s.f, s.mu_b, s.n)
    right = rf.TransitionMoment(s.n, s.mu_a, s.O)
    for i in (3, 4, 7):
        for tol in (1.e-4, 1.e-8):
            tensor = rf.evaluate_property_isr(
                state, left*right/(s.w_n-s.w_1), [s.n], excited_state=i,
                freqs_in=[(s.w_1, s.w_f/2), (s.w_2, s.w_f/2)],
                perm_pairs=[(s.mu_a, s.w_1), (s.mu_b, s.w_2)],
                conv_tol=tol, max_iter=160)
            value = 6.*np.vdot(tensor, tensor)-2.*abs(np.trace(tensor))**2
            yield dict(root=i, response_tol=tol, circular=value, table=TABLE[i, 3])


def compare(r, records):
    for root, energies, p, m, q, versions in records:
        assert_allclose(r.energy, energies, atol=1.e-8, rtol=0.)
        value = _rotation(energies, root, p, m, q)
        actual = [x[root:root+1] for x in (r.electric, r.magnetic, r.quadrupole)]
        err = _signed(actual, [x[None] for x in (p, m, q)])
        assert err < 1.e-6, err
        assert abs(r.rotatory_strength[root]-value) < 5.e-4, (root, value)
        yield dict(root=root, gpu=r.backend == 'gpu', tensor=err, reference=value,
                   result=r.rotatory_strength[root], delta=r.rotatory_strength[root]-value,
                   energy=_max(r.energy-energies), **versions)


def author(large=False, gpu=False):
    mf = peroxide(large)
    refs = list(original(mf, large, project=large))
    r = tp.analyze(_solve(mf, len(refs), gpu), block_size=24)
    yield from compare(r, refs)


def table(gpu=False):
    """Table S1 peroxide, including the ordinary length-gauge TPA control."""
    mf = peroxide(True)
    a = _solve(mf, 8, gpu)
    r = tp.analyze(a, block_size=24)
    origin = r.metadata['origin']+np.full(3, 10./BOHR)
    t = tp.analyze(a, block_size=24, origin=origin)
    electric = tpa.analyze(a, block_size=24)
    helicity = np.array([1., 1j, 0.])/np.sqrt(2.)
    length = 30.*electric.strength((helicity, helicity))
    op = adc_ops.analyze(a)
    numbers = np.column_stack((a.E*HARTREE2EV, a.P, op['R_velocity'], length,
                               r.rotatory_strength))
    errors = np.max(abs(numbers-TABLE), axis=0)
    delta = _max(t.rotatory_strength-r.rotatory_strength)
    assert np.all(errors < [.005, .00005, .00005, .09, .06]), errors
    assert delta < 1.e-7, delta
    return r, dict(gpu=gpu, HF=mf.e_tot, dimension=r.metadata['dimension'],
                   data=numbers.tolist(), errors=errors.tolist(),
                   parallel=electric.parallel.tolist(),
                   residual=_max(r.residual), origin=delta, terms=_max(t.terms-r.terms),
                   magnetic=_max(t.magnetic-r.magnetic), quadrupole=_max(t.quadrupole-r.quadrupole))


CASES = {'water': 5, 'lih': 3, 'h2': 2, 'chiral': 4, 'peroxide': 4, 'frozen': 4, 'd3': 2}
H4 = 'H 0 0 0; H .76 .04 -.03; H .08 .24 1.6; H 0 .98 1.65'


def twisted(hand=1.):
    """Two equilateral triangles at opposite phases, with a chiral D3 point group."""
    return radc_cvs.reference([
        ('H', (.57*np.cos(t), .57*np.sin(t), .36*k)) for k in (-1, 1)
        for t in np.arange(3)*2.*np.pi/3.+k*.17*hand])


def _grid_moments(mol, origin):
    """Integrate the transition current against 1 and r without AO multipoles."""
    from pyscf import dft
    grid = dft.gen_grid.Grids(mol).set(level=9).build()
    moments = np.zeros((4, 3, mol.nao, mol.nao))
    for start in range(0, len(grid.weights), 8192):
        sl = slice(start, start+8192)
        xyz, weights = grid.coords[sl], grid.weights[sl]
        ao = dft.numint.eval_ao(mol, xyz, deriv=1)
        for channel, w in zip(moments, (np.ones(len(xyz)), *(xyz-origin).T), strict=True):
            channel += (ao[0]*(w*weights)[:, None]).T @ ao[1:]
    ops = moments.reshape(12, mol.nao, mol.nao)
    return .5*(ops-ops.swapaxes(1, 2))


def _columns(mf, frozen, nf, fit, origin, *, grid=False):
    """Full spin-adapted determinant eigenbasis and ordered p and r*p moments."""
    occ = tuple(i for i in range(mf.mol.nelec[0]) if i not in frozen)
    n = len(occ)*(len(mf.mo_occ)-len(frozen)-len(occ))
    dim = n+n*(n+1)//2
    pairs = [(f, k) for f in range(nf) for k in range(dim) if k != f]
    d = uadc_xas.determinants(
        mf.to_uhf(), (occ, occ), nroots=None, frozen=(frozen, frozen),
        correlate_core=True, include_double_core=True, spin_basis=radc_cvs._highest_weight,
        ao_eri=adc_df.ao_fit(mf.mol) if fit else None, state_pairs=pairs)
    mol = mf.mol
    if grid:
        ops = _grid_moments(mol, origin)
    else:
        p = -mol.intor('int1e_ipovlp', comp=3)
        with mol.with_common_orig(origin):
            rp = mol.intor('int1e_irp', comp=9)
        # Work with the nine unsymmetrized Cartesian products throughout.
        # The diagonal commutator is proportional to the number operator.
        rp = rp+.5*np.eye(3).reshape(9, 1, 1)*mol.intor_symmetric('int1e_ovlp')
        assert_allclose(rp+rp.swapaxes(-2, -1), 0., atol=1.e-12)
        ops = np.concatenate((p, rp))
    # Use the same AO ordering for both densities. Reversing the two
    # skew moments together leaves the product unchanged.
    ground = np.einsum('snij,xij->nx', d.transition, ops)
    excited = np.zeros((nf, dim, 12))
    excited[tuple(np.array(pairs).T)] = np.einsum('snij,xij->nx', d.state_pairs, ops)
    # The final-to-itself moment and ground diagonal vanish by time reversal.
    denominator = d.energy[None, :]-d.energy[:nf, None]/2.
    ordered = np.einsum('fki,kj,fk->fij', excited, ground, 1./denominator)
    full = ordered+ordered.transpose(0, 2, 1)
    return d.energy, full[:, :3, :3], full[:, 3:, :3].reshape(nf, 3, 3, 3)


def _decompose(x):
    """Resolve each r_a p_b into axial and symmetric parts."""
    m = np.empty((len(x), 3, 3))
    q = np.empty_like(m)
    sym = x+x.swapaxes(1, 2)
    for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        m[:, :, i] = .5*(x[:, j, k]-x[:, k, j])
        q[:, :, i] = sym[:, :, j, k]-sym[:, :, k, j]
    return m, q


def _angular(s, x, photon):
    """Angular quadrature of the helicity slope from r*p, prior to decomposition."""
    result = np.zeros(len(s))
    linear = np.zeros(len(s))
    circular = np.zeros(len(s))
    points, weights = np.polynomial.legendre.leggauss(6)
    for z, w in zip(points, weights):
        u = np.sqrt(1.-z*z)
        for phi in np.arange(13)*(2.*np.pi/13):
            c, t = np.cos(phi), np.sin(phi)
            k = np.array([u*c, u*t, z])
            a = np.array([z*c, z*t, -u])
            b = np.cross(k, a)
            linear += w/26.*(k @ s @ k)**2
            for h in (-1., 1.):
                e = (a+1j*h*b)/np.sqrt(2.)
                z0 = e @ s @ e
                circular += w/52.*abs(z0)**2
                z1 = 1j*np.einsum('a,c,d,facd->f', k, e, e, x)
                result += w/26.*h*2.*(z0.conj()*z1).real
    return 15.*result/(2.*photon**3), linear/photon**4, circular/photon**4


def _distance(ref, r):
    """A single real rotation for all three tensors in each multiplet."""
    x = np.stack(ref, axis=1).reshape(-1, 27)
    y = np.stack((r.electric, r.magnetic, r.quadrupole), axis=1).reshape(-1, 27)
    gram = tensor = 0.
    for group in r.groups:
        a, b = x[list(group)], y[list(group)]
        u, _, v = np.linalg.svd(a @ b.T)
        tensor = max(tensor, _max(a-u @ v @ b))
        gram = max(gram, _max(a.T @ a-b.T @ b)/(1.+_max(a.T @ a)))
    return tensor, gram


def determinants(name, fit=False, gpu=False):
    if name in ('full', 'grid', 'peroxide'):
        mf, frozen = peroxide(), (tuple(range(6)) if name == 'peroxide' else ())
    elif name == 'd3':
        mf, frozen = twisted(), ()
    elif name == 'chiral':
        mf, frozen = radc_cvs.reference(H4), ()
    else:
        mf, frozen = ap.molecule(name)
    nf = 2 if name in ('full', 'grid') else CASES[name]
    origin = [.73, -.54, 1.23]
    energy, p, rp = _columns(mf, frozen, nf, fit, origin, grid=name == 'grid')
    adc = adc_ee.solve(mf, nf, frozen=frozen, auxbasis=adc_df.RI if fit else None, gpu=gpu)
    assert_allclose(adc.E, energy[:nf], atol=2.e-10, rtol=0.)
    r = tp.analyze(adc, origin=origin, block_size=1, batch_size=3)
    tensor, gram = _distance((p, *_decompose(rp)), r)
    integrals = _angular(p, rp, energy[:nf]/2.)
    grouped, parallel, circular = (np.array([np.sum(z[list(g)]) for g in r.groups])
                                   for z in integrals)
    angular = _max(grouped-r.rotatory_strength)
    intensity = _max(parallel-r.parallel)
    residual = max(_max(r.residual), _max(r.final_residual))
    assert max(tensor, gram, residual) < 1.e-8, (tensor, gram, residual)
    # The third peroxide root is close to a one-photon pole. Keep the
    # absolute differences and check each scaled error independently.
    scaled = max(_max((grouped-r.rotatory_strength)/(1.+abs(grouped))),
                 _max((parallel-r.parallel)/(1.+abs(parallel))),
                 _max((circular-r.circular)/(1.+abs(circular))))
    assert scaled < 1.e-9, (angular, intensity, scaled)
    gap = float(np.min(abs(energy[:, None]-energy[None, :nf]/2.)))
    return dict(name=name, gpu=gpu, fit=fit, final=nf, intermediate=len(energy),
                tensor=tensor, relative_gram=gram, angular=angular, parallel=intensity,
                circular=_max(circular-r.circular), strength=_max(grouped), scaled=scaled,
                gap=gap, residual=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    for name in ['table', 'full', 'grid', 'author', 'author-large', 'inspect-import',
                 'paper-settings', 'length-settings']:
        switches.add_argument('--'+name, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.inspect_import:
        rows = [inspect_import()]
    elif args.grid:
        rows = [determinants('grid', gpu=args.gpu)]
    elif args.full:
        rows = [determinants('full', gpu=args.gpu)]
    elif args.length_settings:
        rows = length_settings()
    elif args.paper_settings:
        rows = paper_settings()
    elif args.table:
        rows = [table(args.gpu)[1]]
    elif args.author or args.author_large:
        rows = author(args.author_large, args.gpu)
    else:
        rows = (determinants(case, fit, args.gpu) for case, fit in product(CASES, [False, True]))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

"""Derivative tests for double-hybrid TDA and full response."""
from copy import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from benchmarks.dh_td_grad import AUXBASIS, ATOMS, CASES, check, solve
from benchmarks.dh_td_grad_orca import ARCHIVE, model_data
from electrolites import dh_td, dh_td_grad as grad, td_window_grad


@pytest.mark.parametrize('backward', [True, False])
def test_generalized_adjoint(backward):
    """Perturb R in R z = w J z and solve independently with a general eigensolver."""
    from scipy.linalg import eig
    rng = np.random.default_rng(321)
    mask = np.asarray([[True, False, True], [True, True, True]])
    n = mask.sum()

    def symmetric():
        m = rng.normal(size=(n, n))
        return .5*(m+m.T)

    a = np.diag(1.+np.arange(n))+.08*symmetric()
    b = .18*symmetric()
    da, db = symmetric(), symmetric()
    r = np.block([[a, b], [b, a]])
    dr = np.block([[da, db], [db, da]])
    j = np.diag(np.repeat([1., -1.], n))

    def root(h):
        values, v = eig(r+h*dr, j)
        assert not np.iscomplexobj(v) and np.max(abs(values.imag)) == 0.
        k = np.argsort(values.real)[n+1]
        z = v[:, k]
        z /= np.sqrt(z @ j @ z)
        return values[k].real, z*np.sign(z[1])

    w, z = root(0.)
    x, y, g = [np.zeros(mask.shape) for _ in range(3)]
    x[mask], y[mask] = z[:n], z[n:]
    g[mask] = rng.normal(size=n)
    shift = -.31
    td = SimpleNamespace(gen_vind=lambda: (lambda m: m @ (j @ r).T, None))
    ux, uy, info = grad._adjoint(td, w, x, y, mask, g, backward, np, 1.e-8, 1.e-6)
    assert max(info['root_residual'], info['cis_residual']) < 1.e-12
    assert np.all(ux[~mask] == 0.) and np.all(uy[~mask] == 0.)
    u = np.r_[ux[mask], uy[mask]]
    assert abs(u @ j @ z) < 1.e-12

    def value(h):
        e, q = root(h)
        return (1+shift)*e + g[mask] @ (q[:n]+backward*q[n:])

    h = 2.e-5
    fd = (value(-2*h)-8*value(-h)+8*value(h)-value(2*h))/(12*h)
    assert ((1+shift)*z+u) @ dr @ z == pytest.approx(fd, abs=1.e-9, rel=0.)


@pytest.mark.parametrize('case', ['global', 'triplet', 'virtual', 'mask', 'lc-frozen', 'nori-mask'])
def test_reoptimized(case):
    r = check(case)
    assert max(map(abs, r['energy_errors'])) < 1.e-10
    assert r['order'][3:] == ('rks', 'mp2', 'uncorrected', 'correction')
    assert max(r['orbital_residual'], r['root_residual'], r['rotation_residual'],
               r['response_residual'], r['translation']) < 1.e-8
    for row in r['checks']:
        assert row['min_overlap'] > .999
        assert max(map(abs, row['errors'])) < 2.e-7, row


def roots(case):
    model, mode, root, window, projection, doubles = CASES[case]
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    td = solve(mol, model, mode == 'tda', root[0] == 's', window=window)
    return td, dict(model=model, state=int(root[1:]), auxbasis=AUXBASIS,
                    projection=projection, doubles=doubles)


def test_frozen_grid_and_no_integral_derivatives(monkeypatch):
    td, opts = roots('frozen')
    result = grad.analyze(td, decompose=True, **opts)
    fixed = grad.analyze(td, grid_response=False, **opts)
    for prefix in ('', 'ground_'):
        np.testing.assert_allclose(fixed[prefix+'gradient']+result[prefix+'grid'],
                                   result[prefix+'gradient'], atol=1.e-9, rtol=0.)
        assert not np.any(fixed[prefix+'grid'])

    def forbid(*args, **kwargs):
        pytest.fail('unexpected nuclear derivative')

    monkeypatch.setattr(grad._Hybrid, 'nuclear', forbid)
    monkeypatch.setattr(grad.cis_d_grad.Fit, 'gradient', forbid)
    monkeypatch.setattr(grad.triplet_grad, '_contract', forbid)
    np.testing.assert_allclose(grad.dipole(td, decompose=True, **opts), result['dipole'],
                               atol=1.e-10, rtol=0.)
    assert result['response_norm'] > 1.e-5


@pytest.mark.parametrize('case', ['global', 'mask', 'nori-gp'])
def test_projection_phase_and_ground(case):
    td, opts = roots(case)
    r = grad.analyze(td, decompose=True, **opts)
    p = td_window_grad.analyze(td, opts['state'])
    assert r['uncorrected'] == pytest.approx(p['excitation'], abs=1.e-10)
    for k in ('energy', 'gradient', 'density'):
        np.testing.assert_allclose(r['parts']['rks'][k]+r['parts']['uncorrected'][k],
                                   p[k], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(r['parts']['uncorrected']['density'], p['difference'], atol=1.e-9, rtol=0.)
    assert abs(np.sum(r['difference']*td._scf.get_ovlp())) < 1.e-9
    with pytest.raises(ValueError, match='recompute derivatives'):
        dh_td.reweight(r, opts['model'])
    if case == 'nori-gp':
        np.testing.assert_array_equal(r['scaling'], [1.]*4)
        np.testing.assert_array_equal(r['ground_scaling'], [1.]*2)
        standard = grad.analyze(td, **dict(opts, doubles='coulomb'))
        assert abs(r['correction']-standard['correction']) > 1.e-4
        np.testing.assert_array_equal(standard['ground_scaling'], [.36]*2)
        np.testing.assert_allclose(.36*r['parts']['mp2']['energy'], standard['mp2'], atol=1.e-10, rtol=0.)
    projected = grad.analyze(td, **dict(opts, projection='x' if opts['projection'] == 'x+y' else 'x+y'))
    if r['tda']:
        np.testing.assert_allclose(projected['gradient'], r['gradient'], rtol=0., atol=1.e-9)
    else:
        assert abs(projected['correction']-r['correction']) > 1.e-7
    other = copy(td)
    other.xy = [(-x, -y) for x, y in td.xy]
    q = grad.analyze(other, block_size=1, **opts)
    for k in ('gradient', 'ground_gradient', 'density', 'dipole', 'components', 'shift_derivative'):
        np.testing.assert_allclose(r[k], q[k], rtol=0., atol=1.e-9)


def test_guards():
    td, opts = roots('triplet')
    for changes in ({'state': 0}, {'projection': 'renormalized'}, {'doubles': 'orca7-nori'},
                    {'model': 'WB2PLYP'}, {'grid_block': 0}, {'grid_response': None}):
        with pytest.raises(ValueError):
            grad.analyze(td, **dict(opts, **changes))
    with pytest.raises(NotImplementedError, match='degenerate TD root'):
        grad.analyze(td, min_gap=100., **opts)
    with pytest.raises(ValueError, match='pole'):
        grad.analyze(td, denom_tol=100., **opts)
    with pytest.raises(MemoryError):
        grad.analyze(td, max_memory=1.e-8, **opts)
    td.e[0] += 1.e-4
    with pytest.raises(RuntimeError, match='residual'):
        grad.analyze(td, **opts)


def test_keyword_ground_scaling():
    data = json.loads(ARCHIVE.with_name('dh_td_grad_defaults_orca7.json').read_text())
    assert set(data['cases']) == set(dh_td.MODELS)
    for name, row in data['cases'].items():
        family, _, _, scale = model_data('water', name)
        convention = 'orca7-nori' if family == 'nori' else 'coulomb'
        np.testing.assert_array_equal(dh_td._model(name, convention)[2], scale)
        np.testing.assert_array_equal(row['scaling'], scale[:2])
        assert len(row['tda']) == len(row['td']) == 6


def test_full_residual_for_forward_projection():
    td, opts = roots('mask')
    assert opts['projection'] == 'x'
    # Keep the forward amplitudes and the X,Y normalization unchanged.
    # A forward-only residual check would miss this stale Y.
    x, y = td.xy[opts['state']-1]
    td.xy[opts['state']-1] = x, -y
    with pytest.raises(RuntimeError, match='TD eigenvector residual'):
        grad.analyze(td, **opts)


@pytest.mark.parametrize('case', ['global', 'triplet', 'lc', 'frozen'])
def test_native_driver(case):
    from pyscf.tdscf.rks import TDDFT
    selected, opts = roots(case)
    mf = selected._scf
    td = mf.TDA() if CASES[case][1] == 'tda' else TDDFT(mf)
    td.set(singlet=selected.singlet, nstates=opts['state'], max_cycle=150, conv_tol=1.e-8, lindep=1.e-16)
    if case == 'frozen':
        native = dh_td.solve_frozen(td, 1, solver='dense')
    else:
        # These small matrices allow a complete, unshifted Koopmans basis.
        # Avoid nearly dependent Davidson expansions in the native solver.
        x0 = td.get_init_guess(mf, nstates=selected.pair_count)
        td.kernel(x0=x0)
        native = td
    baseline = grad.analyze(selected, **opts)
    variant = grad.analyze(native, **opts)
    for k in ('gradient', 'energy', 'density', 'dipole', 'ground_gradient'):
        np.testing.assert_allclose(variant[k], baseline[k], atol=1.e-8, rtol=0.)


def test_charge_and_negative_frequency_partner():
    mol = gto.M(atom='He 0 0 0; H .12 -.06 .95', basis='sto-3g', charge=1, verbose=0)
    name = 'B2PLYP'
    from pyscf.tdscf.rks import TDDFT
    mf = dh_td.reference(mol, name)
    mf.small_rho_cutoff = 0.
    mf.grids.level = 0
    mf.run(conv_tol=1.e-13)
    td = dh_td.solve_window(TDDFT(mf).set(nstates=1), solver='dense')
    origin = np.asarray([.34, -.18, 1.3])
    a = grad.analyze(td, name, auxbasis=AUXBASIS)
    b = grad.analyze(td, name, auxbasis=AUXBASIS, origin=origin, gradient=False)
    assert a['pair_count'] == 1
    assert a['root_gap'] == pytest.approx(2*a['uncorrected'], abs=1.e-12)
    assert a['response_norm'] > 1.e-7
    for key in ('dipole', 'ground_dipole'):
        np.testing.assert_allclose(b[key], a[key]-origin, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(a['excitation_dipole'], b['excitation_dipole'], atol=1.e-10, rtol=0.)


def test_orca_derivative_components():
    from benchmarks.dh_td_grad_orca import compare
    rows = list(compare(cases=['water/B2PLYP/td', 'h2co/WB2PLYP/tda'], roots=['s3'], parts=True))
    assert len(rows) == 2
    water, h2co = rows
    for row in rows:
        assert row['root_residual'] < 1.e-10
        for axis, v in row['errors'].items():
            assert abs(v['total']-v['ground']-v['excitation']) < 1.e-10
            assert abs(v['excitation']-v['uncorrected']-v['correction']) < 1.e-10
            assert abs(v['ground']-v['rks']-v['mp2']) < 1.e-10
            if axis.startswith('g'):
                assert abs(v['total']) < 3.e-6
                assert abs(v['correction']) < 1.e-6
    assert max(abs(v['total']) for v in water['errors'].values()) < 4.e-6
    # Preserve the larger ORCA step sensitivity of this parent response.
    field = h2co['errors']['f1']
    assert -1.7e-4 < field['uncorrected'] < -1.5e-4
    assert abs(field['correction']) < 2.e-6


def test_orca_step_scan():
    from benchmarks.dh_td_grad_orca import inputs, slopes
    assert len(list(inputs())) == 268
    assert len(list(inputs(scan=True))) == 33
    row, = slopes(cases=['h2co/WB2PLYP/tda'], roots=['s3'])
    assert row['axis'] == 'f1'
    assert row['steps'] == [.00005, .0001, .0002, .0004, .0008]
    assert abs(row['slopes'][2]-row['slopes'][1]) > .0002


def test_orca_grid_controls():
    from benchmarks.dh_td_grad_orca import _slopes, inputs
    controls = json.loads(ARCHIVE.with_name('dh_td_grad_grids_orca7.json').read_text())
    assert set(controls) == {'78', '87', '88'}
    assert sum(len(list(inputs(grid=k))) for k in controls) == 42
    controls['77'] = json.loads(ARCHIVE.read_text())
    values = {}
    for key, data in controls.items():
        row = data['cases']['water/WB2PLYP/td']
        if key != '77':
            assert row['points'] == [99468 if x == '7' else 117963 for x in key]
        field = -_slopes(row, 'f1', data['field_step_au'])
        values[key] = field[0]+field[1]+field[data['columns'].index('S2')]
    assert abs(values['77']-values['87']) > .001
    assert abs(values['77']-values['78']) < 1.e-6
    assert abs(values['87']-values['88']) < 1.e-6

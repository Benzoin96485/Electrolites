"""Conservation and fixed-weight field derivatives with scalar effective cores."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

from benchmarks import atomic_response_ecp as native, multipole_ecp
from benchmarks.triplet_grad import _polish
from electrolites import atomic_response, multipole, stockholder
from test_magnetic_ecp import CHANNELS, LOCAL, RICH, _run, molecule


ORIGIN = np.array([.7, -.11, -.54])
MODELS = ['orca7', 'valence_hf']


def check_molecular(mf, x):
    ref = multipole.polarizability(mf, x['frequency'], origin=x['origin'], tau=x['tau'],
                                   velocity=False)
    assert_allclose(x['analytic'], ref['dipole_dipole'], atol=4.e-8, rtol=0.)
    q = x['analytic_quadrupole_response']
    assert_allclose(q[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
                    ref['quadrupole_dipole'], atol=4.e-8, rtol=0.)
    assert_allclose(x['charge_response_error'], x['charge_response'].sum(0), atol=1.e-13)
    assert_allclose(x['quadrupole_error'], x['quadrupole_response'].sum(0)-q, atol=1.e-13)
    assert_allclose(x['quadrature_error'], x['polarizability'].sum(0)-x['analytic'], atol=1.e-13)


@pytest.mark.parametrize('spin,xc', [(0, None), (1, None), (0, 'pbe0'), (1, 'pbe')])
def test_atomic_finite_fields(spin, xc):
    mf = _run(molecule(spin=spin), xc)
    _polish(mf)

    def both(ref, polar):
        return {p: atomic_response.analyze(ref, proatoms=p, level=1, polar=polar, origin=ORIGIN)
                for p in MODELS}

    def moments(x):
        return np.column_stack((x['charges'], x['dipole'], x['quadrupole'].reshape(-1, 9)))

    target = both(mf, True)
    for j in range(3):
        values = []
        for h in (2.e-4, -2.e-4, 1.e-4, -1.e-4):
            trial = multipole.with_field(mf, efield=h*np.eye(3)[j], origin=ORIGIN)
            trial.run(dm0=mf.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-9)
            assert trial.converged
            _polish(trial)
            values.append(both(trial, False))
        for p, x in target.items():
            a, b, c, d = (moments(trial[p]) for trial in values)
            finite = (8*(c-d)-(a-b))/(12.e-4)
            expected = np.column_stack((x['charge_response'][:, j], x['polarizability'][..., j],
                                        x['quadrupole_response'][..., j].reshape(-1, 9)))
            print('field', spin, xc, j, p, abs(finite-expected).max())
            assert_allclose(finite, expected, atol=5.e-7, rtol=1.e-8)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('freq', [0., .08, -.11j])
def test_common_origin(model, freq):
    mf = _run(molecule(spin=1))
    r = mf.mol.atom_coords()-ORIGIN
    grids = dft.gen_grid.Grids(mf.mol)
    grids.level = 2
    grids.build(with_non0tab=False)
    opts = dict(grids=grids, proatoms=model)
    site = stockholder.hirshfeld(mf, **opts)
    a = atomic_response.analyze(mf, freq=freq, **opts)
    b = atomic_response.analyze(mf, origin=ORIGIN, freq=freq, block_size=1317, **opts)
    assert b['ngrid'] == len(grids.weights)
    assert_allclose(b['charges'], site['charges'], atol=2.e-12, rtol=0.)
    assert_allclose(b['dipole'], site['dipole']+r*b['charges'][:, None], atol=2.e-12, rtol=0.)
    cross = r[:, :, None]*site['dipole'][:, None, :]
    q = site['quadrupole']+cross+cross.transpose(0, 2, 1)
    q += r[:, :, None]*r[:, None, :]*b['charges'][:, None, None]
    assert_allclose(b['quadrupole'], q, atol=2.e-12, rtol=0.)
    dq = a['charge_response']
    assert_allclose(b['charge_response'], dq, atol=1.e-9, rtol=0.)
    alpha = a['polarizability']
    assert_allclose(b['polarizability'], alpha-ORIGIN[:, None]*dq[:, None, :], atol=1.e-9, rtol=0.)
    cross = np.einsum('i,ajk->aijk', ORIGIN, alpha)
    q1 = a['quadrupole_response']-cross-cross.swapaxes(1, 2)
    q1 += np.einsum('i,j,ak->aijk', ORIGIN, ORIGIN, dq)
    assert_allclose(b['quadrupole_response'], q1, atol=1.e-8, rtol=0.)
    check_molecular(mf, b)
    if model == 'valence_hf':
        for key in ('proatom_electrons', 'proatom_residual', 'proatom_angular', 'proatom_energy'):
            assert_allclose(b[key], site[key], atol=2.e-12, rtol=0.)


@pytest.mark.parametrize('spin', [0, 1])
def test_dynamic_tpss(spin):
    mf = _run(molecule(spin=spin), 'tpss')
    for freq in (0., .04, .11j):
        a, b = (atomic_response.analyze(mf, freq=freq, level=1, tau=tau)
                for tau in ('canonical', 'dobson'))
        for x in (a, b):
            check_molecular(mf, x)
        if freq:
            assert abs(a['polarizability']-b['polarizability']).max() > 1.e-7
        else:
            assert_allclose(a['polarizability'], b['polarizability'], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('driver', [scf.RHF, scf.UHF, scf.uhf.UHF])
def test_ecp_hf1e(driver):
    mol = gto.M(atom='Li .12 -.3 .2', spin=1, unit='bohr', basis={'Li': RICH},
                ecp={'Li': [2, [LOCAL]+CHANNELS]}, verbose=0)
    mf = driver(mol).run(conv_tol=1.e-13)
    for model in MODELS:
        x = atomic_response.analyze(mf, proatoms=model, level=3, freq=.08j)
        check_molecular(mf, x)
        assert_allclose(x['charges'], 0., atol=1.e-9)
        assert_allclose(x['dipole'], 0., atol=1.e-9)
        assert_allclose(x['polarizability'][0], x['analytic'], atol=1.e-8)


def test_scalar_guards(monkeypatch):
    mf = _run(molecule())
    with pytest.raises(NotImplementedError, match='all-electron'):
        atomic_response.analyze(mf, proatoms='spherical_hf')
    for kwargs in (dict(tau='bad'), dict(tau='dobson'), dict(polar=False, tau='dobson')):
        with pytest.raises(ValueError, match='tau'):
            atomic_response.analyze(mf, level=0, **kwargs)
    with pytest.raises(NotImplementedError, match='spherical'):
        atomic_response.analyze(_run(molecule(cart=True)))
    for polar in (True, False):
        with monkeypatch.context() as m:
            m.setattr(mf.mol, 'has_ecp_soc', lambda: True)
            with pytest.raises(NotImplementedError, match='spin-orbit'):
                atomic_response.analyze(mf, polar=polar)
        with monkeypatch.context() as m:
            m.setattr(mf, 'with_solvent', object(), raising=False)
            with pytest.raises(NotImplementedError, match='vacuum'):
                atomic_response.analyze(mf, polar=polar)


@pytest.mark.parametrize('name', multipole_ecp.SYSTEMS)
def test_native_ecp(name):
    rows = json.loads(native.DATA.read_text())
    mf = multipole_ecp.reference(name, '')
    for tag, freq in native.FREQUENCIES.items():
        key = f'{name}-{tag}'
        a = atomic_response.analyze(mf, freq=freq, level=5, tail_bounds=True)
        b = atomic_response.analyze(mf, freq=freq, level=5, proatoms='valence_hf')
        assert a['proatoms'] == 'orca7' and b['proatoms'] == 'valence_hf'
        for x in (a, b):
            err = native.errors(mf, x, rows[key])
            assert max(err['molecular'].values()) < 5.e-8, err
            assert max(err['sums'].values()) < 7.e-7, err
            check_molecular(mf, x)
        # Switching weights must only redistribute the integrals among atoms.
        for part in ('charges', 'dipole', 'quadrupole', 'charge_response',
                     'polarizability', 'quadrupole_response'):
            assert_allclose(a[part].sum(0), b[part].sum(0), atol=1.e-10, rtol=0.)
            bounds = ('charge' if part == 'charges' else part)+'_bounds'
            lo, hi = np.moveaxis(a[bounds], -1, 0)
            assert (lo <= a[part]).all() and (a[part] <= hi).all()
        raw = native.errors(mf, a, rows[key])['atomic']
        err = native.errors(mf, b, rows[key])['atomic']
        assert max(raw.values()) < dict(rbh=.010, hi=.0013, rbp=1.e-7, teh2p=.0008)[name]
        if name != 'rbp':
            assert raw['alpha'] < err['alpha'] and raw['charge'] < err['charge']
        else:
            assert_allclose(a['polarizability_bounds'][..., 0], a['polarizability_bounds'][..., 1])
        print(key, 'nominal', raw, 'valence HF', err)


def test_native_scan():
    data = json.loads(native.DATA.read_text())
    assert {key: row['input'] for key, row in data.items()} == dict([*native.inputs(), *native.scan()])
    rows = [data[k] for k, _ in native.scan() if k.startswith('rbh')]
    assert np.all(np.diff([r['points'] for r in rows]) > 0)
    residual = [native.orca_sum('rbh', r)['alpha'] for r in rows]
    assert np.all(np.diff(residual) < 0)
    assert residual[0] > .006 and residual[-1] < 9.e-6
    assert np.ptp([r['analytic'][2][2] for r in rows]) < 1.e-7
    for name in ('hi', 'teh2p'):
        key = name+'-stat'
        coarse, fine = data[key], data[key+'-14']
        assert max(native.orca_sum(name, r)['alpha'] for r in (coarse, fine)) < 3.e-7
        assert_allclose(coarse['analytic'], fine['analytic'], atol=1.e-7, rtol=0.)
        assert abs(np.subtract(coarse['polarizability'], fine['polarizability'])).max() > .001


def test_diffuse_grid():
    mf = multipole_ecp.reference('rbh', '')
    opts = dict(level=5, freq=.08)
    plain = atomic_response.analyze(mf, **opts)
    g = dft.gen_grid.Grids(mf.mol)
    g.level = 5
    g.radi_method = dft.radi.gauss_chebyshev
    g.build(with_non0tab=False)
    matched = atomic_response.analyze(mf, grids=g, **opts)
    for key in ('charges', 'polarizability', 'quadrupole_response'):
        assert_allclose(plain[key], matched[key], atol=1.e-10, rtol=0.)
    assert abs(plain['quadrature_error']).max() < 1.e-7


def test_tail_intervals():
    from types import SimpleNamespace
    from electrolites._hirshfeld import radial_weights
    from electrolites._polar_response import density_response

    mf = multipole_ecp.reference('hi', '')
    mol = mf.mol
    # Outer points, mixed coordinate signs and negative quadrature weights.
    coords = np.array([[1., -1., 8.6], [-3., 7., 5.], [2., -1., 10.], [.4, -.1, 2.]])
    weights = np.array([14., -21., 1., -.03])
    grids = SimpleNamespace(coords=coords, weights=weights)
    opts = dict(origin=ORIGIN, grids=grids, block_size=2, tail_bounds=True)
    x = atomic_response.analyze(mf, freq=.08, **opts)
    site = stockholder.hirshfeld(mf, grids=grids, tail_bounds=True)
    assert_allclose(x['charge_bounds'], site['charge_bounds'], atol=1.e-13, rtol=0.)
    b = atomic_response.analyze(mf, polar=False, **opts)
    for key in ('charge_bounds', 'dipole_bounds', 'quadrupole_bounds'):
        assert_allclose(x[key], b[key], atol=1.e-13, rtol=0.)
    assert 'charge_response_bounds' not in b

    ao = dft.numint.eval_ao(mol, coords)
    r = mol.atom_coords()
    dist = np.linalg.norm(r[:, None]-coords, axis=2)
    w, lower, upper = radial_weights([53, 1], np, tail_bounds=True)(dist)
    with mol.with_common_orig(ORIGIN):
        dip = mol.intor_symmetric('int1e_r', comp=3)
    d1, _ = density_response(mf, dip, np, 1.e-10, 80, .08)
    u = coords-ORIGIN
    delta = np.stack((lower-w, upper-w))
    # Evaluate both complete endpoint changes independently at each point.
    # Each scalar term may reverse the maximizing endpoint.
    for i, d in enumerate([mf.make_rdm1(), *d1]):
        rho = np.einsum('gi,ij,gj->g', ao, d, ao)
        for key, factors in (('charge', np.ones(len(coords))), ('dipole', u),
                             ('quadrupole', u[:, :, None]*u[:, None, :])):
            endpoints = np.einsum('sag,g,g...->sag...', delta, -weights*rho, factors)
            change = np.stack((endpoints.min(0).sum(1), endpoints.max(0).sum(1)), axis=-1)
            if i:
                name = 'polarizability' if key == 'dipole' else key+'_response'
                value, interval = x[name][..., i-1], x[name+'_bounds'][..., i-1, :]
            else:
                value = x['charges' if key == 'charge' else key]
                interval = x[key+'_bounds']
            assert np.max(change[..., 1]-change[..., 0]) > 1.e-12
            assert_allclose(interval, value[..., None]+change, atol=2.e-13, rtol=0.)
    with pytest.raises(ValueError, match='tail_bounds'):
        atomic_response.analyze(mf, proatoms='valence_hf', tail_bounds=True)
    with pytest.raises(ValueError, match='tail_bounds'):
        atomic_response.analyze(mf, tail_bounds='yes')


def test_polaratom_sign_probes():
    from benchmarks import atomic_response_tails as tails

    data = json.loads(tails.DATA.read_text())
    assert {k: r['input'] for k, r in data.items()} == dict(tails.inputs())
    for key, row in data.items():
        alpha, coeff, other = tails.density(key)
        assert (coeff < 0.).all() and other < 1.e-14
        assert_allclose(alpha, row['analytic'], atol=1.e-15, rtol=1.e-9)
        pairs = np.asarray(row['atomic'][1:]).reshape(-1, 2)
        assert_allclose(pairs[:, 0], pairs[:, 1], atol=1.e-14, rtol=1.e-7)
    for _, observed, limit, spin in tails.compare(data):
        assert_allclose(limit, spin, atol=3.2e-8, rtol=0.)
        for ratios in observed[:2]:
            np.testing.assert_array_equal(np.sign(ratios), np.sign(spin))
        assert (observed[2][spin < 0.] == 0.).all()


def test_all_electron_pair():
    mol = gto.M(atom='He .1 .2 .3; H .2 -.3 1.2', charge=1, basis='6-31g',
                unit='bohr', verbose=0)
    mf = _run(mol, 'tpss')
    site = stockholder.hirshfeld(mf, level=2, tail_bounds=True)
    for freq in (0., .04):
        for tau in ('canonical', 'dobson'):
            x = atomic_response.analyze(mf, level=2, freq=freq, tau=tau, tail_bounds=True)
            assert x['ngrid'] == site['ngrid']
            assert_allclose(x['charge_bounds'], site['charge_bounds'], atol=1.e-12, rtol=0.)
            check_molecular(mf, x)

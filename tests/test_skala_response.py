"""Skala 1.1 kernel, static response and TDA, including model-free controls."""
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto
import pytest

from electrolites import _skala, skala


class _Functional:
    """Spin-symmetric double-precision model with interatomic and spin coupling."""
    def get_exc(self, f):
        rho, tau, grad = (f[k] for k in ('density', 'kin', 'grad'))
        w = f['grid_weights']
        x = (f['grid_coords'] - f['coarse_0_atomic_coords'][1]).square().sum(1)
        r = (w*rho*(-x).exp()).sum(1)
        local = w*(.2*rho**2 + .01*grad.square().sum(1) + .03*rho*tau)
        return -.005*r.sum()**2 - .003*r.square().sum() + .0001*local.sum()


@pytest.fixture(params=(0, 1), ids=('rks', 'uks'))
def solution(request, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(_skala, 'load', lambda *a: (_Functional(), torch.device('cpu')))
    spin = request.param
    if spin:
        m = gto.M(atom='H 0 0 0; He 1.1 .5 .2', spin=spin, basis='6-31g', verbose=0)
    else:
        m = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
    mf = skala.ks(m, None, level=0, with_d3=False, block_size=512)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    assert mf.converged
    return mf


def _central(function, dm, d, h=1.e-4):
    return (function(dm+h*d) - function(dm-h*d))/(2*h)


def test_density_response(solution):
    import torch
    mf = solution
    dm = mf.make_rdm1()
    raw = np.random.default_rng(65).normal(size=dm.shape)
    d = .5*(raw+raw.swapaxes(-1, -2))
    batch = np.stack((d, -.35*d), axis=mf.mol.spin)
    with torch.no_grad():
        xc = mf.xc_response(dm, batch)
        potential = mf.gen_response(mf.mo_coeff.copy(), mf.mo_occ.copy(), hermi=1)
        value = potential(d)
    expected = _central(lambda p: mf.xc_energy(p)[1], dm, d)
    np.testing.assert_allclose(xc, np.stack((expected, -.35*expected), axis=mf.mol.spin),
                               atol=2.e-11, rtol=0)
    np.testing.assert_allclose(value, _central(lambda p: mf.get_veff(dm=p), dm, d),
                               atol=3.e-10, rtol=0)
    np.testing.assert_allclose(potential(batch), np.stack((value, -.35*value), axis=mf.mol.spin),
                               atol=2.e-11, rtol=0)
    np.testing.assert_allclose(mf.gen_response(hermi=0)(raw), value, atol=1.e-12, rtol=0)
    np.testing.assert_array_equal(mf.gen_response(hermi=2)(raw-raw.swapaxes(-1, -2)), 0.)
    if mf.mol.spin:
        np.testing.assert_allclose(mf.gen_response(with_j=False)(d), expected, atol=2.e-11, rtol=0)
    else:
        np.testing.assert_allclose(mf.gen_response(singlet=True)(d), value, atol=1.e-12, rtol=0)
        base = np.stack((dm, dm))*.5
        perturbation = np.stack((d, -d))*.5
        a, b = _central(lambda p: mf.xc_energy(p)[1], base, perturbation)
        np.testing.assert_allclose(mf.gen_response(singlet=False)(d), .5*(a-b), atol=2.e-11, rtol=0)


def test_clamped_field(solution):
    mf = solution
    mol = mf.mol
    core = mf.get_hcore()
    dm = mf.make_rdm1()
    r = mol.intor_symmetric('int1e_r', comp=3)
    result = mf.polarizability(tol=1.e-10)
    assert result['residual'] < 1.e-9 and result['reciprocity_error'] < 1.e-9
    direction = np.array([.7, -.2, .4])

    def dipole(h):
        trial = mf.copy()
        trial.chkfile = None
        trial.get_hcore = lambda *args: core+h*np.einsum('i,ijk->jk', direction, r)
        trial.kernel(dm0=dm)
        assert trial.converged
        p = trial.make_rdm1()
        return -np.einsum('xij,ji->x', r, p.sum(0) if p.ndim == 3 else p)

    delta = _central(dipole, 0., 1.)
    np.testing.assert_allclose(result['dipole_dipole'] @ direction, delta, atol=2.e-5, rtol=0)


def test_tda_matrix(solution):
    mf = solution
    for spin in ([None] if mf.mol.spin else [True, False]):
        td = mf.TDA()
        td.singlet, td.conv_tol = spin, 1.e-9
        vind, gaps = td.gen_vind()
        a = vind(np.eye(len(gaps)))
        np.testing.assert_allclose(a, a.T, atol=2.e-11, rtol=0)
        e, xy = td.kernel(nstates=3)
        assert len(xy) == 3 and td.converged.all()
        assert np.max(td.residuals) <= 1.e-9
        np.testing.assert_allclose(e, np.linalg.eigvalsh(a)[:3], atol=1.e-10, rtol=0)
        if spin is False:
            np.testing.assert_array_equal(td.oscillator_strength(), 0.)
        assert td.nuc_grad_method().base is td
        with pytest.raises(RuntimeError, match='solve'):
            mf.TDDFT().nuc_grad_method()
        with pytest.raises(NotImplementedError):
            td.get_ab()


def test_guards(solution):
    mf = solution
    dm = mf.make_rdm1()
    response = mf.gen_response(hermi=1)
    for d in (np.triu(dm), dm.astype(complex), np.full_like(dm, np.nan), dm.ravel()):
        with pytest.raises(ValueError):
            response(d)
        with pytest.raises(ValueError):
            mf.xc_response(dm, d)
    with pytest.raises(ValueError):
        mf.gen_response(hermi=3)
    with pytest.raises(ValueError):
        mf.gen_response(mo_coeff=mf.mo_coeff*.95)
    with pytest.raises(ValueError):
        mf.polarizability(tol=0.)
    with pytest.raises(ValueError):
        mf.TDA().kernel(nstates=500)
    td = mf.TDDFT()
    td.frozen = 1
    with pytest.raises(NotImplementedError):
        td.gen_vind()
    with pytest.raises(NotImplementedError):
        td.kernel()
    with pytest.raises(NotImplementedError):
        mf.dRPA()
    with pytest.raises(ValueError, match='positive'):
        mf.Hessian(tol=0.)
    hessian = mf.Hessian()
    mf.grids.weights[0] += .01
    with pytest.raises(RuntimeError, match='stale'):
        hessian.kernel()
    with pytest.raises(RuntimeError, match='stale'):
        response(dm)
    mf.reset(mf.mol.copy())
    with pytest.raises(RuntimeError, match='stale'):
        response(dm)
    with pytest.raises(RuntimeError, match='converged'):
        mf.polarizability()


def test_linear_and_singular_features(solution):
    mf = solution
    dm = mf.make_rdm1()

    class Linear:
        def get_exc(self, f):
            return f['density'].sum()+f['grad'].sum()+f['kin'].sum()

    class Singular(Linear):
        def get_exc(self, f):
            x = f['density']
            return super().get_exc(f) + (x-x.detach()).pow(1.5).sum()

    mf._model = Linear()
    np.testing.assert_array_equal(mf.xc_response(dm, dm), 0.)
    mf._model = Singular()
    with pytest.raises(FloatingPointError, match='second derivative'):
        mf.xc_response(dm, dm)


def _archive(device):
    path = Path(__file__).parents[1]/'benchmarks/data'/f'skala_response_{device}.json'
    return json.loads(path.read_text())


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_response_archive(device):
    """Independent projector, finite fields and model products, without the weights."""
    archive = _archive(device)
    ref = _archive('microsoft')
    assert archive['device'] == device and not archive['reference'] and ref['reference']
    assert archive['cases'].keys() == ref['cases'].keys() == {
        f'{name}-{basis}-{level}' for name in ('water', 'amidogen')
        for basis, level in (('sto-3g', 0), ('def2-svp', 0), ('def2-svp', 1))}
    for key, row in archive['cases'].items():
        other = ref['cases'][key]
        assert all(other[k] == row[k] for k in ('atom', 'basis', 'spin', 'level', 'ngrid'))
        assert abs(other['energy']-row['energy']) < 1.e-7
        for k in ('norms', 'products'):
            np.testing.assert_allclose(row['response'][k], other['response'][k], atol=5.e-7, rtol=0)
        for item in (row, other):
            a = np.array(item['response']['products'])
            np.testing.assert_allclose(a, a.T, atol=1.e-8, rtol=0)
            steps, errors = np.array(item['response']['fd']).T
            np.testing.assert_array_equal(steps, [.004, .002, .001, .0001])
            assert max(errors[:3]) < 1.3e-4 and errors[1] < 4.e-5 and errors[3] < 3.e-4
        if row['level']:
            continue
        assert row['residual'] < 3.e-7 and row['reciprocity_error'] < 2.e-7
        assert other['dense'].keys() == row['tda'].keys() == (
            {'unrestricted'} if row['spin'] else {'singlet', 'triplet'})
        for channel, exact in other['dense'].items():
            assert exact['min_static'] > 0 and exact['skew'] < 1.e-7
            td = row['tda'][channel]
            assert len(td['energies']) == 3 and max(td['residuals']) <= 3.e-6
            for k in ('energies', 'strengths'):
                np.testing.assert_allclose(td[k], exact[k], atol=1.e-6, rtol=0)
            if 'alpha' in exact:
                np.testing.assert_allclose(row['dipole_dipole'], exact['alpha'], atol=2.e-5, rtol=0)
            if row['basis'] == 'sto-3g':
                central = other['dense_fd'][channel]
                for k in ('energies', 'strengths'):
                    np.testing.assert_allclose(central[k], exact[k], atol=3.e-5, rtol=0)
                if 'alpha' in exact:
                    np.testing.assert_allclose(central['alpha'], exact['alpha'], atol=2.e-4, rtol=0)
        if row['basis'] == 'def2-svp':
            if device == 'cuda':
                pair = row['paired']
                assert max(pair['same_density']) < 1.5e-7
                if row['spin']:
                    assert min(pair['same_backend']) > 10*max(pair['same_density'])
                    assert abs(pair['combined']/min(pair['same_backend'])-1) < .1
            assert [a['step'] for a in row['fields']] == [.004, .002, .001]
            for i, field in enumerate(row['fields']):
                mu = np.asarray(field['dipoles'])
                e = np.asarray(field['energies'])
                h = field['step']
                alpha = (mu[1::2]-mu[::2]).T/(2*h)
                diag = (2*row['energy']-e[::2]-e[1::2])/h**2
                a = np.array(row['dipole_dipole'])
                np.testing.assert_allclose(alpha, a, atol=(.004, .001, .0005)[i], rtol=0)
                np.testing.assert_allclose(diag, np.diag(a), atol=(.02, .05, .2)[i], rtol=0)


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('name', ('water', 'amidogen'))
def test_checkpoint_response(name, device):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip(f'set ELECTROLITES_SKALA_{device.upper()} to the 1.1 checkpoint')
    ref = _archive('microsoft')['cases'][f'{name}-sto-3g-0']
    mol = gto.M(atom=ref['atom'], spin=ref['spin'], basis=ref['basis'], verbose=0)
    mf = skala.ks(mol, checkpoint, level=0, device=device)
    mf.kernel()
    assert mf.converged
    td = mf.TDA()
    td.kernel(nstates=3)
    exact = ref['dense']['unrestricted' if mol.spin else 'singlet']
    np.testing.assert_allclose(td.e, exact['energies'], atol=1.e-6, rtol=0)
    np.testing.assert_allclose(td.oscillator_strength(), exact['strengths'], atol=1.e-6, rtol=0)
    a = mf.polarizability()
    np.testing.assert_allclose(a['dipole_dipole'], exact['alpha'], atol=2.e-5, rtol=0)
    refpath = Path(__file__).parents[1]/'benchmarks/data/skala_casida_microsoft.json'
    full = json.loads(refpath.read_text())['cases'][f'{name}-sto-3g']
    expect = full['channels']['unrestricted' if mol.spin else 'singlet']
    td = mf.CasidaTDDFT()
    td.kernel(nstates=3)
    np.testing.assert_allclose(td.e, expect['energies'], atol=1.e-6, rtol=0)
    np.testing.assert_allclose(td.oscillator_strength(), expect['strengths'], atol=1.e-6, rtol=0)
    np.testing.assert_allclose(mf.polarizability(.08j)['dipole_dipole'],
                               expect['response'][3]['alpha'], atol=2.e-5, rtol=0)


def test_iterative_roots():
    """Exercise the large-space solver without a checkpoint or LibXC."""
    from types import SimpleNamespace
    from electrolites._skala_td import _eigh
    n = 61
    d = np.linspace(.21, 3., n)
    d[:5] = [.15, .2, .2000001, .2000002, .2000003]
    q = np.random.default_rng(192).normal(size=(n, 5))*.03
    matrix = np.diag(d)+q @ q.T
    args = SimpleNamespace(nstates=3, max_memory=128, max_cycle=80, lindep=1.e-12,
                           verbose=0, get_precond=lambda diag: diag)
    x0 = np.eye(n)[:6]
    w, x = _eigh(args, lambda z: z @ matrix, d, x0, 1.e-9)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(matrix)[:3], atol=1.e-10, rtol=0)
    np.testing.assert_allclose(x @ matrix, w[:, None]*x, atol=1.e-9, rtol=0)
    args.max_cycle = 1
    with pytest.raises(RuntimeError, match='converge'):
        _eigh(args, lambda z: z @ matrix, d, x0, 1.e-9)


def _flatten_amplitude(amplitude, spin):
    if spin:
        return np.concatenate([a.ravel() for a in amplitude])
    return amplitude.ravel()*np.sqrt(2.)


def test_full_casida(solution):
    """Verify both excitation blocks and the driven equation at complex frequency."""
    mf = solution
    spin = mf.mol.spin
    for singlet in ([None] if spin else [True, False]):
        tda = mf.TDA()
        tda.singlet = singlet
        vind, gaps = tda.gen_vind()
        a = vind(np.eye(len(gaps))).T
        b = a-np.diag(gaps)
        liouvillian = np.block([[a, b], [-b, -a]])
        roots = np.linalg.eigvals(liouvillian)
        assert np.max(abs(roots.imag)) < 1.e-9
        td = mf.TDDFT()
        td.singlet, td.conv_tol = singlet, 1.e-9
        energies, xy = td.kernel(nstates=len(gaps))
        np.testing.assert_allclose(energies, np.sort(roots.real)[len(gaps):], atol=1.e-10, rtol=0)
        x, y = (np.stack([_flatten_amplitude(t[i], spin) for t in xy]) for i in (0, 1))
        v = np.hstack((x, y))
        np.testing.assert_allclose(v @ liouvillian.T, v*energies[:, None], atol=1.e-10, rtol=0)
        np.testing.assert_allclose(x @ x.T-y @ y.T, np.eye(len(gaps)), atol=1.e-10, rtol=0)
        assert np.max(td.residuals) < 1.e-9
        if singlet is False:
            np.testing.assert_array_equal(td.oscillator_strength(), 0.)
            continue
        mu = td.transition_dipole()
        for f in (.13, .13j, -.13):
            spectral = mu.T @ ((2*energies/(energies**2-f**2))[:, None]*mu)
            result = mf.polarizability(f, tol=1.e-10)
            assert result['frequency'] == f
            np.testing.assert_allclose(result['dipole_dipole'], spectral, atol=1.e-8, rtol=0)
        with pytest.raises(RuntimeError, match='electric response'):
            mf.polarizability(energies[0], tol=1.e-10)
    for freq in (True, np.nan, np.inf, .05+.03j):
        with pytest.raises(ValueError, match='frequency'):
            mf.polarizability(freq)


def test_casida_instability(solution, monkeypatch):
    mf = solution
    td = mf.TDDFT()
    # A negative eigenvalue of the squared-frequency operator is an
    # instability. The remaining positive roots must never hide it.
    def unstable(_):
        return (lambda x: -x), np.ones(4), (lambda x: x)
    monkeypatch.setattr(td, '_actions', unstable)
    with pytest.raises(RuntimeError, match='nonpositive'):
        td.kernel(nstates=1)


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_casida_archive(device):
    base = Path(__file__).parents[1]/'benchmarks/data'
    ref = json.loads((base/'skala_casida_microsoft.json').read_text())
    record = json.loads((base/f'skala_casida_{device}.json').read_text())
    assert record['device'] == device and not record['reference'] and ref['reference']
    assert ref['frequencies'] == record['frequencies'] == [
        [0., 0.], [.05, 0.], [.08, 0.], [0., .08], [0., .3]]
    assert ref['cases'].keys() == record['cases'].keys() == {
        f'{name}-{basis}' for name in ('water', 'amidogen') for basis in ('sto-3g', 'def2-svp')}
    for key, row in record['cases'].items():
        other = ref['cases'][key]
        assert all(other[k] == row[k] for k in ('atom', 'basis', 'spin', 'ngrid'))
        assert abs(other['energy']-row['energy']) < 1.e-7
        assert other['channels'].keys() == row['channels'].keys() == (
            {'unrestricted'} if row['spin'] else {'singlet', 'triplet'})
        for name, channel in row['channels'].items():
            exact = other['channels'][name]
            assert exact['skew'] < 1.e-7
            assert len(channel['energies']) == 3 and max(channel['residuals']) <= 3.e-6
            for k in ('energies', 'strengths', 'deexcitation'):
                np.testing.assert_allclose(channel[k], exact[k], atol=1.e-6, rtol=0)
            assert min(channel['deexcitation']) > 0
            if name == 'triplet':
                np.testing.assert_array_equal(channel['strengths'], 0.)
                continue
            assert len(channel['response']) == len(exact['response']) == 5
            for r, t in zip(channel['response'], exact['response']):
                assert t['spectral_error'] < 1.e-10
                assert r['residual'] < 1.e-6 and r['reciprocity_error'] < 3.e-7
                np.testing.assert_allclose(r['alpha'], t['alpha'], atol=5.e-5, rtol=0)
            # Imaginary-axis polarizabilities decrease away from zero for
            # a stable reference and real electric dipole transition moments.
            traces = [np.trace(channel['response'][j]['alpha']) for j in (0, 3, 4)]
            assert traces[0] > traces[1] > traces[2] > 0.


def test_explicit_curvature(solution):
    """Isolate fixed-density XC and its AO derivative from the coupled equations."""
    import torch
    from electrolites._skala_moving_grid import explicit_xc

    mf, dm = solution, solution.make_rdm1()
    with torch.no_grad():
        grad, h, v = explicit_xc(mf, dm)
    np.testing.assert_allclose(grad, mf.xc_energy(dm, nuclear=True)[1], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(h, h.transpose(1, 0, 3, 2), atol=1.e-12, rtol=0)
    for array in (h, v):
        np.testing.assert_allclose(array.sum(0), 0., atol=1.e-12)
    mol = mf.mol
    d = np.random.default_rng(248).normal(size=grad.shape)
    d /= np.linalg.norm(d)
    step = 5.e-5
    gradients, potentials = [], []
    for sign in (-1, 1):
        xyz = mol.atom_coords()+sign*step*d
        mf.reset(mol.set_geom_(xyz, unit='Bohr', inplace=False))
        gradients.append(mf.xc_energy(dm, nuclear=True)[1])
        potentials.append(mf.xc_energy(dm)[1])
    for analytic, records in ((np.einsum('ax,abxy->by', d, h), gradients),
                              (np.einsum('ax,ax...->...', d, v), potentials)):
        np.testing.assert_allclose(analytic, (records[1]-records[0])/(2*step), atol=1.e-9, rtol=0)


def test_relaxed_curvature(solution, monkeypatch):
    """Differentiate the *entire* gradient and dipole including moving orbitals."""
    mf = solution
    mol, dm = mf.mol, mf.make_rdm1()
    env = mol._env.copy()
    hess = mf.Hessian(tol=1.e-10)
    h = hess.kernel()
    np.testing.assert_array_equal(mol._env, env)
    np.testing.assert_array_equal(h, h.transpose(1, 0, 3, 2))
    assert hess.response_residual < 1.e-9
    assert max(hess.translation_error, hess.charge_error, hess.reciprocity_error) < 1.e-8
    np.testing.assert_array_equal(hess.hess_disp, 0.)
    # A Maxwell check solves three electric perturbations instead of 3N
    # nuclear perturbations, and differentiates the variational gradient.
    from benchmarks.skala_mixed_check import _electric
    from electrolites._nuclear_response import _origin
    with _origin(mol):
        electric, _ = _electric(mf, 1.e-10)
    np.testing.assert_allclose(hess.dipole_derivative, electric['apt'], rtol=0, atol=1.e-9)
    # Neither initial projection nor isotope substitution needs another solve.
    monkeypatch.setattr(hess, 'kernel', lambda: pytest.fail('second response calculation'))
    ir = hess.ir()
    doubled = hess.ir(mass=2*mol.atom_mass_list(isotope_avg=True))
    np.testing.assert_allclose(ir['frequency'], np.sqrt(2)*doubled['frequency'], atol=1.e-9)
    np.testing.assert_allclose(ir['ir_intensity'], 2*doubled['ir_intensity'], atol=1.e-9)
    with pytest.raises(ValueError):
        hess.ir(mass=np.zeros(mol.natm))
    d = np.random.default_rng(40).normal(size=(mol.natm, 3))
    d /= np.linalg.norm(d)
    # A displaced orbital residual is amplified by 1/step in the difference.
    mf.conv_tol_grad = 1.e-10
    step = 5.e-4
    gradients, moments = [], []
    for sign in (-1, 1):
        xyz = mol.atom_coords()+sign*step*d
        mf.reset(mol.set_geom_(xyz, unit='Bohr', inplace=False))
        mf.kernel(dm0=dm)
        assert mf.converged
        gradients.append(mf.nuc_grad_method().kernel())
        moments.append(mf.dip_moment(unit='AU', verbose=0))
    dg = (gradients[1]-gradients[0])/(2*step)
    dmu = (moments[1]-moments[0])/(2*step)
    np.testing.assert_allclose(dg, np.einsum('ax,abxy->by', d, h), atol=2.e-6, rtol=0)
    expected = np.einsum('ax,axy->y', d, ir['dipole_derivative'])
    np.testing.assert_allclose(dmu, expected, atol=2.e-6, rtol=0)
    with pytest.raises(RuntimeError, match='stale'):
        hess.ir()


def test_curvature_guards(solution, monkeypatch):
    from electrolites._skala_moving_grid import explicit_xc
    mf = solution
    with monkeypatch.context() as m:
        m.setattr(mf, 'get_hcore', lambda *_: None)
        with pytest.raises(NotImplementedError, match='unperturbed'):
            mf.Hessian().kernel()
    dm = mf.make_rdm1()
    mf.grids.weights[0] += .01
    with pytest.raises(ValueError, match='weights'):
        explicit_xc(mf, dm)
    mf.grids.weights[0] -= .01
    mf.mo_energy = np.zeros_like(mf.mo_energy)
    with pytest.raises(ValueError, match='gap'):
        mf.Hessian().kernel()


def test_static_cubic(solution, monkeypatch):
    """Fields, geometry, Pulay terms, nonzero third XC and projected activities."""
    import torch
    from electrolites import skala_hessian, vibrations

    class Functional(_Functional):
        def get_exc(self, f):
            rho, w = f['density'], f['grid_weights']
            return super().get_exc(f) + .0005*(w*rho**3/(1+rho)).sum()

    mf = solution
    mf._model = Functional()
    mf.conv_tol_grad = 1.e-11
    mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    mol, dm = mf.mol, mf.make_rdm1()
    core = mf.get_hcore()
    r = mol.intor_symmetric('int1e_r', comp=3)
    env = mol._env.copy()
    tol = 1.e-10
    with torch.no_grad():
        beta = mf.hyperpolarizability(tol=tol)
        original = skala_hessian._solve_nuclear
        count = []

        def solve(*args, **kwargs):
            count.append(True)
            return original(*args, **kwargs)

        monkeypatch.setattr(skala_hessian, '_solve_nuclear', solve)
        data = mf.raman(tol=tol, laser_nm=532.)
        assert len(count) == 1
    np.testing.assert_array_equal(mol._env, env)
    np.testing.assert_allclose(beta, data['hyperpolarizability'], rtol=0, atol=1.e-9)
    np.testing.assert_allclose(data['polarizability'], mf.polarizability(tol=tol)['dipole_dipole'],
                               rtol=0, atol=1.e-9)
    assert data['field_residual'] < 1.e-9 and data['nuclear_residual'] < 1.e-9
    for key in ('alpha_skew', 'beta_skew', 'derivative_skew', 'translation_residual'):
        assert data[key] < 1.e-9
    da = data['derivative']
    np.testing.assert_allclose(da, mf.raman_derivative(tol=tol), rtol=0, atol=1.e-9)
    if mol.natm == 3:
        other = vibrations.raman_modes(mol, data['hessian'], da, laser_nm=532.)
        for key in ('activity', 'depolarization', 'stokes', 'frequency'):
            np.testing.assert_allclose(data[key], other[key], rtol=1.e-8, atol=1.e-10)
    else:
        assert len(data['frequency']) == 1

    def field(vec):
        trial = mf.copy()
        trial.chkfile = None
        trial.get_hcore = lambda *args: core+np.einsum('x,xij->ij', vec, r)
        trial.kernel(dm0=dm)
        assert trial.converged
        return trial.polarizability(tol=tol)['dipole_dipole']

    for axis in np.eye(3):
        actual = _central(field, 0., axis, h=1.e-4)
        expected = beta @ axis
        np.testing.assert_allclose(actual, expected, rtol=2.e-5, atol=2.e-6)

    d = np.random.default_rng(123).normal(size=(mol.natm, 3))
    d /= np.linalg.norm(d)

    def geom(shift):
        displaced = mol.set_geom_(mol.atom_coords()+shift, unit='Bohr', inplace=False)
        mf.reset(displaced)
        mf.kernel(dm0=dm)
        assert mf.converged
        return mf.polarizability(tol=tol)['dipole_dipole']

    actual = _central(geom, 0., d, h=1.e-4)
    expected = np.einsum('ax,axij->ij', d, da)
    np.testing.assert_allclose(actual, expected, rtol=2.e-6, atol=2.e-6)


def test_cubic_linear_empty_spin(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(_skala, 'load', lambda *a: (_Functional(), torch.device('cpu')))
    mol = gto.M(atom='He 0 .1 .2; H .2 -.1 1', charge=2, spin=1, basis='6-31g', verbose=0)
    mf = skala.ks(mol, None, level=0, with_d3=False)
    mf.conv_tol_grad = 1.e-9
    mf.kernel()
    assert mf.converged and mf.nelec == (1, 0)
    base = mf.raman()
    assert len(base['activity']) == 1 and base['activity'][0] > 0.
    mass = mol.atom_mass_list(isotope_avg=True)
    doubled = mf.raman(hessian=base['hessian'], mass=2*mass)
    np.testing.assert_allclose(base['activity'], 2*doubled['activity'], rtol=1.e-7, atol=1.e-9)
    np.testing.assert_allclose(base['depolarization'], doubled['depolarization'], atol=1.e-9)
    # Shifting a charged molecule changes the absolute dipole, but all
    # higher field derivatives are invariant, including the Pulay terms.
    origin = np.array([-1.2, .5, 2.3])
    shifted = mol.set_geom_(mol.atom_coords()+origin, unit='Bohr', inplace=False)
    trial = skala.ks(shifted, None, level=0, with_d3=False)
    trial.conv_tol_grad = mf.conv_tol_grad
    trial.kernel(dm0=mf.make_rdm1())
    assert trial.converged
    change = trial.dip_moment(unit='AU', verbose=0)-mf.dip_moment(unit='AU', verbose=0)
    np.testing.assert_allclose(change, mol.charge*origin, atol=2.e-8, rtol=0)
    translated = trial.raman_derivative(return_info=True)
    for key in ('polarizability', 'hyperpolarizability', 'derivative'):
        np.testing.assert_allclose(translated[key], base[key], atol=1.e-7, rtol=0)
    with pytest.raises(ValueError, match='laser_nm'):
        mf.raman(laser_nm=-1.)
    with pytest.raises(ValueError, match='temperature'):
        mf.raman(laser_nm=532., temperature=0.)


def test_cubic_guards(solution, monkeypatch):
    mf = solution
    with pytest.raises(ValueError, match='Hessian'):
        mf.raman(hessian=np.zeros((3, 3)))
    with pytest.raises(ValueError, match='positive tolerance'):
        mf.hyperpolarizability(max_cycle=0)
    with monkeypatch.context() as patch:
        patch.setattr(mf, 'get_hcore', lambda *args: None)
        with pytest.raises(NotImplementedError, match='unperturbed'):
            mf.hyperpolarizability()
    with monkeypatch.context() as patch:
        patch.setattr(mf, 'mo_energy', np.zeros_like(mf.mo_energy))
        with pytest.raises(ValueError, match='gap'):
            mf.hyperpolarizability()
    mf.converged = False
    with pytest.raises(RuntimeError, match='converged'):
        mf.raman_derivative()


def test_cubic_rotation_diagnostic():
    from electrolites.skala_cubic import _rotation
    xyz = np.array([[0., 0., 0.], [0., 0., 1.]])
    alpha = np.diag([2., 2., 3.])
    # alpha = 2 I + n n^T, n the unit vector of a linear bond.
    da = np.zeros((2, 3, 3, 3))
    for i in (0, 1):
        da[:, i, i, 2] = da[:, i, 2, i] = [-1., 1.]
    assert _rotation(xyz, alpha, da) == (0., 1.)
    with pytest.warns(RuntimeWarning, match='angular-grid'):
        assert _rotation(xyz, alpha, da*5.) == (4., 1.)


def _excited_roots(mf, singlet, n=3, *, casida=False):
    td = mf.TDDFT() if casida else mf.TDA()
    td.singlet, td.conv_tol, td.chkfile = singlet, 1.e-10, None
    td.kernel(nstates=n)
    assert all(td.converged)
    return td


@pytest.mark.parametrize('casida', [False, True], ids=['tda', 'casida'])
def test_excited_derivatives(solution, casida):
    """Compare relaxed energies to analytic gradients and permanent dipoles."""
    from benchmarks.skala_cubic_check import _field_run, _geometry

    class Cubic(_Functional):
        def get_exc(self, f):
            rho = f['density']
            return super().get_exc(f)+.0005*(f['grid_weights']*rho**3/(1+rho)).sum()

    mf = solution
    mf._model = Cubic()
    mf.max_cycle, mf.diis_space = 120, 12
    mf.conv_tol, mf.conv_tol_grad = 1.e-14, 1.e-10
    mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    mol, dm = mf.mol, mf.make_rdm1()
    xyz = mol.atom_coords()
    d = np.random.default_rng(36).normal(size=xyz.shape)
    d /= np.linalg.norm(d)
    axis = np.array([1., -2., 2.])/3
    for singlet in ([None] if mol.spin else [False, True]):
        td = _excited_roots(mf, singlet, casida=casida)
        similarity, metric = td.state_similarity(td, return_metric=True)
        np.testing.assert_allclose(metric, np.eye(3), rtol=0, atol=1.e-10)
        np.testing.assert_allclose(similarity.diagonal(), 1., rtol=0, atol=1.e-10)
        if casida:
            with pytest.raises(NotImplementedError, match='state_similarity'):
                td.state_overlap(td)
        else:
            np.testing.assert_allclose(td.state_overlap(td), np.eye(3), rtol=0, atol=1.e-10)
        grad = td.Gradients(tol=1.e-10)
        result = grad.kernel(state=1, with_dipole=True, return_info=True)
        assert result['energy_error'] < 2.e-9 and result['translation_error'] < 1.e-9
        np.testing.assert_allclose(td.relaxed_dipole(tol=1.e-10), result['dipole'], atol=1.e-9, rtol=0)
        np.testing.assert_allclose(grad.kernel(), result['gradient'], atol=1.e-9, rtol=0)

        def energies(trial, nuclear_energy=0.):
            shifted = _excited_roots(trial, singlet, casida=casida)
            match = td.follow_state(shifted, return_info=True)
            score = match['similarity' if casida else 'overlap']
            assert score > .99999 and match['margin'] > .9
            if not casida:
                assert match['margin'] > .995
            w = shifted.e[match['state']-1]
            return np.array([trial.e_tot+nuclear_energy+w, w])

        def field(h):
            trial = _field_run(mf, axis*h)
            return energies(trial, -mol.atom_charges() @ xyz @ (axis*h))

        def displacement(h):
            return energies(_geometry(mf, xyz+d*h))

        dipoles = np.stack((result['dipole'], result['difference_dipole']))
        slopes = [(d*result[k]).sum() for k in ('gradient', 'excitation_gradient')]
        np.testing.assert_allclose(-_central(field, 0., 1., h=2.e-4), dipoles @ axis, rtol=0, atol=2.e-6)
        np.testing.assert_allclose(_central(displacement, 0., 1.), slopes, rtol=0, atol=2.e-6)
        np.testing.assert_allclose(mf.make_rdm1(), dm, rtol=0, atol=1.e-14)


@pytest.mark.parametrize('casida', [False, True], ids=['tda', 'casida'])
def test_excited_determinant_tracking(solution, casida):
    """Check every signed overlap against explicit spin Slater determinants."""
    from benchmarks.skala_cubic_check import _geometry
    from benchmarks.skala_tda_check import _det_overlap

    def vectors(td, part):
        values = [pair[part] for pair in td.xy]
        if td.singlet is None:
            return np.stack([np.hstack([a.ravel(), b.ravel()]) for a, b in values])
        sign = 1. if td.singlet else -1.
        return np.stack([np.hstack((a.ravel(), sign*a.ravel())) for a in values])

    mf = solution
    xyz = mf.mol.atom_coords()
    xyz[0] += [.01, -.02, .005]
    trial = _geometry(mf, xyz)
    determinants = _det_overlap(mf, trial)
    for singlet in ([None] if mf.mol.spin else [True, False]):
        td = _excited_roots(mf, singlet, casida=casida)
        other = _excited_roots(trial, singlet, n=4, casida=casida)
        x, u = vectors(td, 0), vectors(other, 0)
        xx = x @ determinants @ u.T
        if casida:
            y, v = vectors(td, 1), vectors(other, 1)
            yy = y @ determinants @ v.T
            norm1 = np.linalg.norm(np.hstack((x, y)), axis=1)
            norm2 = np.linalg.norm(np.hstack((u, v)), axis=1)
            raw = (xx+yy)/np.outer(norm1, norm2)
            np.testing.assert_allclose(td.state_similarity(other, return_metric=True)[1],
                                       xx-yy, atol=1.e-12, rtol=0)
        else:
            raw = xx
            np.testing.assert_allclose(td.state_overlap(other), raw, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(td.state_similarity(other), raw, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(other.state_similarity(td), raw.T, atol=1.e-12, rtol=0)
        assert td.follow_state(other) == 1
        with pytest.raises(RuntimeError, match='ambiguous'):
            td.follow_state(other, min_overlap=1.)
        if not mf.mol.spin:
            with pytest.raises(ValueError, match='spin'):
                td.state_similarity(_excited_roots(trial, not singlet, casida=casida))
        with pytest.raises(ValueError, match='same excitation model'):
            td.state_similarity(_excited_roots(trial, singlet, casida=not casida))


@pytest.mark.parametrize('casida', [False, True], ids=['tda', 'casida'])
def test_excited_state_guards(solution, casida):
    from copy import copy
    from electrolites.skala_tda_grad import _States
    mf = solution
    singlet = None if mf.mol.spin else True
    with pytest.raises(RuntimeError, match='solve'):
        (mf.TDDFT() if casida else mf.TDA()).Gradients()
    td = _excited_roots(mf, singlet, n=2, casida=casida)
    grad = td.Gradients()
    with pytest.raises(ValueError, match='one-based'):
        grad.kernel(state=0)
    with pytest.raises(RuntimeError, match='nearly degenerate'):
        td.Gradients(min_gap=2.).kernel(state=1)
    with pytest.raises(ValueError, match='overlap'):
        td.follow_state(td, min_overlap=1.1)
    # Controlled swaps and degeneracy for the matching code only.
    swap = copy(td)
    swap.xy = td.xy[::-1]
    swap._excited_states = _States(swap)
    assert td.follow_state(swap) == 2
    with pytest.raises(RuntimeError, match='nearly degenerate'):
        swap.follow_state(swap, min_gap=2.)
    swap.e = np.repeat(td.e[0], 2)
    swap._excited_states = _States(swap)
    with pytest.raises(RuntimeError, match='nearly degenerate'):
        swap.follow_state(swap)
    # Ask for the last root to check the extra solve. Keep the original roots.
    old_e = td.e.copy()
    last = td.relaxed_dipole(state=2, return_info=True)
    np.testing.assert_array_equal(td.e, old_e)
    assert np.isfinite(last['root_gap'])
    if casida:
        old_xy = td.xy
        td.xy = [(a, b if i else a) for i, (a, b) in enumerate(old_xy)]
        with pytest.raises(RuntimeError, match='stale'):
            td.state_similarity(td)
        td.xy = old_xy
    td.e[0] *= 1.1
    with pytest.raises(RuntimeError, match='stale'):
        grad.kernel()
    td.kernel(nstates=2)
    with pytest.raises(RuntimeError, match='stale'):
        grad.kernel()
    current = td.Gradients()
    mf.mo_energy = np.zeros_like(mf.mo_energy)
    with pytest.raises(RuntimeError, match='stale'):
        current.kernel()


def test_tda_static_instability(solution, monkeypatch):
    """A positive TDA spectrum alone cannot exclude an unstable A+B."""
    mf = solution
    td = mf.TDA()
    size = len(td.gen_vind()[1])
    assert size <= 24
    a = np.linspace(.4, 1.2, size)

    def action(x):
        return np.asarray(x)*a

    monkeypatch.setattr(td, '_actions', lambda mf: (action, np.ones(size), action))
    td.kernel(nstates=2)
    assert min(td.e) > 0.
    with pytest.raises(RuntimeError, match='unstable'):
        td.nuc_grad_method().kernel()


@pytest.mark.parametrize('casida', [False, True], ids=['tda', 'casida'])
def test_excited_one_electron(monkeypatch, casida):
    """An empty beta spin block still has a well-defined occupied determinant."""
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(_skala, 'load', lambda *a: (_Functional(), torch.device('cpu')))
    mol = gto.M(atom='He 0 .1 .2; H .2 -.1 1', charge=2, spin=1, basis='6-31g', verbose=0)

    def solve(m):
        mf = skala.ks(m, None, level=0, with_d3=False)
        mf.conv_tol_grad = 1.e-9
        mf.kernel()
        return _excited_roots(mf, None, n=2, casida=casida)

    ref = solve(mol)
    shift = np.array([.12, -.05, .23])
    moved = solve(mol.set_geom_(mol.atom_coords()+shift, unit='Bohr', inplace=False))
    assert ref.follow_state(moved) == 1
    z = ref.state_density()
    np.testing.assert_array_equal(z['total'][1], 0.)
    np.testing.assert_allclose(z['total'], moved.state_density()['total'], rtol=0, atol=5.e-8)
    left = ref.Gradients().kernel(with_dipole=True, return_info=True)
    right = moved.Gradients().kernel(with_dipole=True, return_info=True)
    for key in ('difference_dipole', 'gradient'):
        np.testing.assert_allclose(left[key], right[key], rtol=0, atol=5.e-8)
    np.testing.assert_allclose(right['dipole']-left['dipole'], mol.charge*shift, atol=5.e-8, rtol=0)


def test_casida_similarity_metric(solution):
    """A unit pseudo-norm allows a raw cross metric larger than one."""
    from copy import copy
    from electrolites.skala_tda_grad import _States
    singlet = None if solution.mol.spin else True
    tda = _excited_roots(solution, singlet)
    td = _excited_roots(solution, singlet, casida=True)

    def scale(a, c):
        return tuple(x*c for x in a) if singlet is None else a*c

    # Synthetic metric-normalized vectors only. No energies or derivatives
    # are inferred from these artificial hyperbolic rotations.
    def rotate(angle):
        fake = copy(td)
        fake.xy = [(scale(a, np.cosh(angle)), scale(a, np.sinh(angle))) for a, _ in tda.xy]
        fake._excited_states = _States(fake)
        return fake

    left, right = rotate(0.), rotate(.6)
    similarity, metric = left.state_similarity(right, return_metric=True)
    expected = np.cosh(.6)/np.sqrt(np.cosh(1.2))
    np.testing.assert_allclose(similarity, np.eye(3)*expected, rtol=0, atol=1.e-12)
    np.testing.assert_allclose(metric, np.eye(3)*np.cosh(.6), rtol=0, atol=1.e-12)
    assert min(metric.diagonal()) > 1.18
    assert left.follow_state(right, min_overlap=.85) == 1
    with pytest.raises(RuntimeError, match='ambiguous'):
        left.follow_state(right, min_overlap=.9)


@pytest.mark.parametrize('casida', [False, True], ids=['tda', 'casida'])
def test_excited_density(solution, casida):
    """One adjoint solution must work for spin-selective probes as well."""
    from benchmarks.skala_density_check import _perturb, operators
    mf, mol = solution, solution.mol
    mf.conv_tol, mf.conv_tol_grad = 1.e-14, 1.e-10
    mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    s = mf.get_ovlp()
    r = mol.intor_symmetric('int1e_r', comp=3)
    for singlet in ([None] if mol.spin else [True, False]):
        td = _excited_roots(mf, singlet, casida=casida)
        with pytest.raises(ValueError, match='one-based'):
            td.state_density(False)
        with pytest.raises(RuntimeError, match='nearly degenerate'):
            td.state_density(min_gap=2.)
        z = td.state_density(state=1, tol=1.e-10)
        assert z['response_residual'] < 1.e-9 and z['trace_error'] < 1.e-12
        assert z['energy_error'] < 1.e-9
        for key in ('ground', 'total', 'unrelaxed_difference', 'difference',
                    'transition', 'relaxation'):
            d = z[key]
            assert d.shape == (2, mol.nao, mol.nao)
            np.testing.assert_allclose(d, d.swapaxes(1, 2), rtol=0, atol=2.e-13)
            expected = mol.nelec if key in ('ground', 'total') else 0.
            np.testing.assert_allclose(np.einsum('sij,ji->s', d, s), expected,
                                       rtol=0, atol=2.e-13)
        np.testing.assert_allclose(z['difference'], z['unrelaxed_difference']+z['relaxation'])
        np.testing.assert_allclose(z['total'], z['ground']+z['difference'])
        np.testing.assert_allclose(np.einsum('xij,sji->x', r, z['transition']),
                                   td.transition_dipole()[0], rtol=0, atol=1.e-12)
        if singlet is False:
            assert np.linalg.norm(z['transition'][0]) > .1
            np.testing.assert_array_equal(z['transition'].sum(axis=0), 0.)
        mu = mol.atom_charges() @ mol.atom_coords()-np.einsum('xij,sji->x', r, z['total'])
        np.testing.assert_allclose(mu, td.relaxed_dipole(tol=1.e-10), rtol=0, atol=2.e-9)
        for key, v in operators(mol):
            if key not in ('common', 'alpha', 'beta'):
                continue

            def sample(step):
                trial = _perturb(mf, step*v)
                other = _excited_roots(trial, singlet, casida=casida)
                j = td.follow_state(other, min_overlap=.99)
                w = other.e[j-1]
                return np.array([w, trial.e_tot+w])

            expected = [(z[k]*v).sum() for k in ('difference', 'total')]
            coarse, fine = [_central(sample, 0., 1., h) for h in (4.e-4, 2.e-4)]
            np.testing.assert_allclose((4*fine-coarse)/3, expected, atol=3.e-6, rtol=0)
        td.e[0] += .01
        with pytest.raises(RuntimeError, match='stale'):
            td.state_density()

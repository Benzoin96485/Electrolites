"""Independent checks of the local orbital optimizers and their safeguards."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

from electrolites import smartscf, trah


def molecule(charge=0, basis='6-31g'):
    return gto.M(atom='O 0 0 0; H 0 .8 .6; H .1 -.75 .62', charge=charge, spin=charge,
                 basis=basis, verbose=0)


def reference(kind, *, fit=False, pcm=False, basis='6-31g'):
    mol = molecule(int(kind in ('UHF', 'UKS', 'ROHF', 'ROKS')), basis)
    if kind.endswith('KS'):
        mf = getattr(dft, kind)(mol, xc='pbe0')
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    else:
        mf = getattr(scf, kind)(mol)
    if fit:
        mf = mf.density_fit()
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
    return mf


def tight(mf):
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    assert mf.converged
    return mf


def test_limited_history_inverse():
    rng = np.random.default_rng(11)
    h = rng.normal(size=(9, 9))
    h = h.T @ h + np.eye(9)
    d = 1./h.diagonal()
    memory = smartscf._Secants(3)
    pairs = []
    for s in rng.normal(size=(7, 9)):
        y = h @ s
        assert memory.add(s, y)
        pairs.append((s, y))
    assert not memory.add(s, -y)
    assert not memory.add(s, y*0)
    assert len(memory.pairs) == 3
    b = np.diag(d)
    for s, y in pairs[-3:]:
        v = np.eye(len(s))-np.outer(s, y)/(s @ y)
        b = v @ b @ v.T + np.outer(s, s)/(s @ y)
    g = rng.normal(size=9)
    np.testing.assert_allclose(memory.apply(g, lambda x: d*x), b @ g, atol=1.e-13)
    np.testing.assert_allclose(memory.apply(y, lambda x: d*x), s, atol=1.e-13)


def test_relative_pulay():
    p = smartscf._Pulay(3)
    g, dx = np.array([.01, .02]), np.array([-.008, -.01])
    assert p.propose(g, dx) is None
    p.move(dx)
    z = np.array([-.001, -.002])
    v = p.propose(g*.1, z)
    np.testing.assert_allclose(v, z/.9, atol=1.e-12, rtol=0.)
    assert np.isfinite(p.propose(g*.1, z)).all()
    p.move(100*dx)
    assert not p.data


def test_small_model_equations():
    # An independent scalar Schur complement fixes the unscaled AH root.
    rng = np.random.default_rng(31)
    a, g = rng.normal(size=(7, 7)), rng.normal(size=7)
    h = a @ a.T+.1*np.eye(7)
    nr, mu = smartscf._projected(h, g, 'nr')
    assert mu == 0.
    np.testing.assert_allclose(h @ nr, -g, atol=1.e-12)
    ah, mu = smartscf._projected(h, g, 'ah')
    root = brentq(lambda t: t + g @ np.linalg.solve(h-t*np.eye(7), g), -100., 0.)
    assert mu == pytest.approx(root, abs=1.e-12)
    assert abs(mu-g @ ah) < 1.e-12
    np.testing.assert_allclose(h @ ah+g, mu*ah, atol=1.e-12)
    assert np.linalg.norm(nr-ah) > .1


def test_flat_and_negative_curvature():
    g = np.array([.01, .02])
    with pytest.raises(smartscf._LocalFailure, match='singular'):
        smartscf._projected(np.diag([0., 1.]), g, 'nr')
    x, mu = smartscf._projected(np.diag([0., 1.]), g, 'ah')
    np.testing.assert_allclose(np.diag([0., 1.]) @ x + g, mu*x, atol=1.e-12)
    assert float(g @ x) < 0
    with pytest.raises(smartscf._LocalFailure, match='zero_reference_weight'):
        smartscf._projected(np.diag([-1.e-6, 1.]), np.array([0., .0001]), 'ah')
    for method in ('ah', 'nr'):
        with pytest.raises(smartscf._LocalFailure, match='negative'):
            smartscf._projected(np.diag([-1., 1.]), np.array([0., .1]), method)


@pytest.mark.parametrize('kind,options', [
    ('RHF', {}), ('UHF', dict(fit=True)), ('RKS', {}), ('UKS', dict(pcm=True)),
])
def test_derivatives_and_local_residual(kind, options):
    mf = tight(reference(kind, **options))
    # Make the reference nonstationary without calling trah.rotate.
    rng = np.random.default_rng(45)
    c = np.array(mf.mo_coeff)
    k = rng.normal(size=c.shape[:-2]+(c.shape[-1],)*2)
    c = c @ expm(.0001*(k-k.swapaxes(-1, -2)))
    model = trah._Model(mf, c, mf.mo_occ, frozen=[0])
    point = trah._Point(model, model.start)
    g = point.g
    x = rng.normal(size=g.size)
    x /= np.linalg.norm(x)

    def energy(step):
        orb = []
        offset = 0
        for block, occ in zip(model.start, model.occ_host):
            p, q = np.where((occ[:, None] < occ) &
                            (np.arange(len(occ))[:, None] > 0) & (np.arange(len(occ)) > 0))
            delta = np.zeros((model.nmo, model.nmo))
            delta[p, q] = x[offset:offset+len(p)]
            offset += len(p)
            orb.append(block @ expm(step*(delta-delta.T)))
        assert offset == len(x)
        dm = mf.make_rdm1(np.array(orb) if model.uhf else orb[0], mf.mo_occ)
        return mf.energy_tot(dm=dm)

    first, second = [], []
    for h in (.004, .002):
        ep, em = energy(h), energy(-h)
        first.append((ep-em)/(2*h))
        second.append((ep+em-2*energy(0.))/h**2)
    assert abs((4*first[1]-first[0])/3-2*g @ x) < 2.e-8
    assert abs((4*second[1]-second[0])/3-2*x @ point.product(x[None])[0]) < 3.e-7
    for method in ('ah', 'nr'):
        dx, info = smartscf._krylov(point, method, 4, 32, 1.e-10)
        assert dx is not None, info
        r = point.product(dx[None])[0]+g-info['shift']*dx
        assert np.linalg.norm(r) < 1.01e-10
        assert abs(info['shift']-(g @ dx if method == 'ah' else 0.)) < 1.e-11
        assert 4 < info['products'] <= 32


@pytest.mark.parametrize('method', ['bfgs', 'ah', 'nr', 'auto'])
@pytest.mark.parametrize('kind', ['RHF', 'RKS', 'UHF', 'UKS'])
def test_against_native_scf(method, kind):
    control = tight(reference(kind))
    mf = reference(kind)
    log = []
    r = smartscf.kernel(mf, method=method, conv_tol_grad=1.e-8, callback=log.append)
    assert r['converged'] and r['stable'] and mf.converged
    assert r['gradient_norm'] < 1.e-8 and r['fallback'] is None
    assert abs(mf.e_tot-control.e_tot) < 1.e-10
    assert abs(mf.energy_tot()-r['e_tot']) < 1.e-10
    np.testing.assert_allclose(mf.make_rdm1(), control.make_rdm1(), atol=3.e-7, rtol=0.)
    assert log == r['history'] and len(log) == r['macro']+r['rejected']
    kinds = {h['kind'] for h in log if h['accepted']}
    if method in ('ah', 'nr'):
        assert method in kinds and kinds.isdisjoint({'bfgs', 'bdiis'})
    else:
        launch = next(t for t in r['events'] if t.get('kind') == 'bfgs')
        assert launch['pairs'] >= 2 and launch['macro'] >= 2 and launch['peak'] <= .0001
        assert kinds.intersection({'bfgs', 'bdiis'})
    assert np.max(np.diff([h['energy'] for h in log])) <= r['energy_floor']


@pytest.mark.parametrize('method', ['bfgs', 'ah', 'nr'])
def test_constrained_minimum(method):
    # Keep everything fixed except one occupied-virtual pair. Optimize
    # its physical angle independently with scalar minimization.
    mf = reference('RHF')
    c, occ = trah._guess(mf, None)
    pair = [4, 5]

    def energy(theta):
        x = c.copy()
        x[:, pair] = c[:, pair] @ np.array([[np.cos(theta), -np.sin(theta)],
                                            [np.sin(theta), np.cos(theta)]])
        return mf.energy_tot(dm=mf.make_rdm1(x, occ))

    control = minimize_scalar(energy, bounds=(-.6, .6), method='bounded',
                              options={'xatol': 1.e-11})
    r = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, method=method, start='local',
                        window=(4, 5), conv_tol_grad=1.e-9)
    assert r['converged'] and r['stable'] and r['constrained']
    assert r['fallback'] is None and abs(r['e_tot']-control.fun) < 1.e-10
    frozen = np.setdiff1d(np.arange(len(occ)), pair)
    np.testing.assert_allclose(c[:, frozen], mf.mo_coeff[:, frozen], atol=1.e-11, rtol=0.)


def test_frozen_spin_blocks_and_no_rotations():
    mf = reference('UHF')
    c, occ = trah._guess(mf, None)
    frozen = ([0, 2, 8], [0, 1])
    r = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, method='ah', frozen=frozen,
                        conv_tol_grad=1.e-8)
    assert r['constrained'] and r['stable'] and r['converged']
    for i, ix in enumerate(frozen):
        np.testing.assert_allclose(mf.mo_coeff[i][:, ix], c[i][:, ix], atol=1.e-11, rtol=0.)
    e, g, _, _ = trah.gradient_hessian(mf, frozen=frozen)
    assert abs(e-r['e_tot']) < 1.e-11 and np.linalg.norm(g) < 1.e-8
    assert np.linalg.norm(trah.gradient_hessian(mf)[1]) > .001
    result = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, frozen=range(c.shape[-1]))
    assert result['stable'] and not result['macro'] and result['products'] == 0


def test_symmetric_saddle_and_mixed_escape():
    mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
    ref = tight(scf.RHF(mol))
    c = np.stack([ref.mo_coeff]*2)
    occ = np.stack([ref.mo_occ/2]*2)
    mf = scf.UHF(mol)
    local = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, method='nr', start='local')
    assert local['status'] == 'unstable' and local['eigenvalues'][0] < -.1
    assert not mf.converged and abs(mf.e_tot-ref.e_tot) < 1.e-10
    log = []
    mixed = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, method='ah', callback=log.append)
    assert mixed['history'] == log and log[0]['kind'] == 'trah_saddle'
    assert mixed['stable'] and mixed['saddles'] and mixed['fallback'] == 'trah'
    assert mf.converged and mf.e_tot < ref.e_tot-.1


@pytest.mark.parametrize('method', ['ah', 'nr'])
def test_second_chance_and_diis_recovery(method, monkeypatch):
    def unavailable(*args):
        return None, dict(reason='micro_limit', products=0, residual=.01)

    monkeypatch.setattr(smartscf, '_krylov', unavailable)
    mf = reference('RHF')
    r = smartscf.kernel(mf, method=method, so_start=.1, conv_tol_grad=1.e-8)
    assert r['converged'] and not r['fallback']
    assert abs(mf.e_tot-tight(reference('RHF')).e_tot) < 1.e-10
    launches = [t for t in r['events'] if t['reason'] == 'launch']
    assert [t['threshold'] for t in launches] == pytest.approx([.1, .01])
    assert launches[1]['macro'] > launches[0]['macro']
    assert r['events'][-1]['retry_threshold'] is None
    assert all(h['kind'] in ('diagonal', 'diis') for h in r['history'])


def test_rejection_restores_density_and_solvent(monkeypatch):
    mf = tight(reference('RHF', pcm=True))
    x = np.zeros((len(mf.mo_occ),)*2)
    x[4, 5] = 1.e-5
    c = mf.mo_coeff @ expm(x-x.T)
    dm = mf.make_rdm1(c, mf.mo_occ)
    e = mf.energy_tot(dm=dm)
    solvent = mf.scf_summary['e_solvent']

    def overshoot(p, *args):
        return -.02*p.g/p.norm, dict(products=0, residual=0.)

    monkeypatch.setattr(smartscf, '_krylov', overshoot)
    r = smartscf.kernel(mf, mo_coeff=c, mo_occ=mf.mo_occ, method='ah',
                        start='local', conv_tol_grad=1.e-10)
    assert not mf.converged and r['status'] == 'local_rejected'
    assert r['macro'] == 0 and r['rejected'] == 3 and r['fallback'] is None
    assert r['fock_builds'] == 5  # initial, 3 trials, one restoration
    assert all(t['trial'] > e and not t['accepted'] for t in r['history'])
    assert [t['step'] for t in r['history']] == pytest.approx([.005, .0025, .00125])
    np.testing.assert_allclose(mf.make_rdm1(), dm, rtol=0., atol=1.e-11)
    assert abs(mf.e_tot-e) < 1.e-11
    assert abs(mf.scf_summary['e_solvent']-solvent) < 1.e-11


def test_bfgs_retirement(monkeypatch):
    monkeypatch.setattr(smartscf._Secants, 'apply', lambda self, g, inverse: -g)
    mf = reference('RHF')
    r = smartscf.kernel(mf, method='bfgs', conv_tol_grad=1.e-8)
    assert r['converged'] and not r['fallback']
    assert abs(mf.e_tot-tight(reference('RHF')).e_tot) < 1.e-10
    assert [e['reason'] for e in r['events']] == ['launch', 'non_descent', 'retire']
    assert r['events'][-1]['saved_diis'] > 0


def test_diagonal_bfgs_and_macro_limit():
    mf = reference('RHF')
    result = smartscf.kernel(mf, max_macro=1, method='bfgs')
    assert result['status'] == 'macro_limit' and not mf.converged
    assert result['macro'] == 1 and result['products'] == 0
    result = smartscf.kernel(mf, dm0=mf.make_rdm1(), method='bfgs',
                             active=0, bdiis=False, check=False, conv_tol_grad=1.e-8)
    assert result['converged'] and result['stable'] is None
    assert not result['products'] and result['fallback'] is None
    kinds = {t['kind'] for t in result['history']}
    assert 'bfgs' in kinds and 'bdiis' not in kinds


def test_guards():
    mf = reference('RHF')
    for bad in (dict(method='trah'), dict(start='local'), dict(start='local', method='nr'),
                dict(conv_tol_grad=0.), dict(max_macro=0), dict(memory=1), dict(active=-1),
                dict(check='yes'), dict(fallback=2), dict(max_searches=False), dict(callback=3),
                dict(dm0=np.array([[np.nan]])), dict(radius=np.inf)):
        with pytest.raises(ValueError):
            smartscf.kernel(mf, **bad)
    c, occ = trah._guess(mf, None)
    with pytest.raises(ValueError, match='integer'):
        smartscf.kernel(mf, mo_coeff=c, mo_occ=occ*.5)
    with pytest.raises(NotImplementedError, match='real'):
        smartscf.kernel(mf, mo_coeff=c+1.j, mo_occ=occ)
    with pytest.raises(ValueError, match='together'):
        smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, dm0=mf.make_rdm1(c, occ))


@pytest.mark.parametrize('kind,method', [('ROHF', 'nr'), ('ROKS', 'ah')])
def test_restricted_open_shell(kind, method):
    ref = tight(reference(kind))
    mf = reference(kind)
    r = smartscf.kernel(mf, method=method, conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['fallback'] is None
    assert abs(r['e_tot']-ref.e_tot) < 1.e-10
    assert any(v['accepted'] and v['kind'] == method for v in r['history'])


def test_auto_activates_ah():
    mf = reference('UHF', basis='def2-svp')
    r = smartscf.kernel(mf, method='auto', conv_tol_grad=1.e-8)
    assert r['converged'] and r['fallback'] is None
    launches = [x['kind'] for x in r['events'] if x['reason'] == 'launch']
    assert launches == ['bfgs', 'ah']
    assert r['history'][-1]['kind'] == 'ah'


def test_orca_archive_independent_replay():
    import json

    from pyscf import ao2mo
    from benchmarks.smartscf_orca import DATA, audit, decks, molecule

    data = json.loads(DATA.read_text())
    assert data['decks'] == dict(decks())
    rows = data['results']
    assert rows['rks-repeat']['energy'] == pytest.approx(rows['rks-nr']['energy'], abs=1.e-10)
    replay = audit(data, directions=True)
    diff = replay['rks-nr']['energy']-replay['rks-ah']['energy']
    assert abs(diff - (rows['rks-read-nr']['initial']-rows['rks-read-ah']['initial'])) < 2.e-9
    assert 9.e-8 < diff < 1.1e-7
    assert replay['rks-ah']['gradient'] < 1.e-5 < replay['rks-nr']['gradient']
    assert rows['rks-nr']['energy'] - rows['rks-ah']['energy'] > .001
    assert max(abs(row['one_error']) for row in replay.values()) < 2.e-9
    assert abs(replay['rks-ah']['jk_error']) < 2.e-9
    assert replay['rks-nr']['jk_error'] == pytest.approx(.001560203, abs=2.e-9)
    # Recompute the grid-independent terms using only occupied integrals.
    # This tests the J/K trace without another SCF or Fock build.
    for name, block in data['occupied'].items():
        mol = molecule(data['decks'][name], 'def2-svp')
        o = np.asarray(block)
        gram = o.T @ mol.intor('int1e_ovlp') @ o
        o = np.linalg.solve(np.linalg.cholesky(gram), o.T).T
        eri = ao2mo.kernel(mol, o, compact=False).reshape((o.shape[1],)*4)
        jk = 2.*np.einsum('iijj->', eri) - .25*np.einsum('ijji->', eri)
        assert abs(jk - replay[name]['jk']) < 5.e-11
    for row in replay.values():
        for point in row['directions']:
            assert abs(point['extrapolated']-point['slope']) < 2.e-8
    for point in replay['rks-nr']['directions']:
        assert point['decrease'] > 5.2e-8
        assert abs(point['slope']+.001447) < 2.e-7

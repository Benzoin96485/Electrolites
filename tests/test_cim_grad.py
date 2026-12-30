"""CIM-MP2 analytic response. Rebuild each displaced SCF and cluster graph."""
import json

import numpy as np
import pytest
from pyscf import gto, mp, scf
from pyscf.data.nist import AU2DEBYE

from benchmarks.cim_grad_orca import CASES, DATA, STEPS
from electrolites._cim_pairs import _cd_pullback
from electrolites.cim import CIM

CHAIN = 'He 0 .2 0; He 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
WATER = 'O 0 0 0; H 0 .76 .6; H 0 -.81 .57; He .6 2.49 .1'


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _scf(mol, *, df=False, dh=None, dm=None):
    mf = scf.RHF(mol)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if dh is not None:
        core = mf.get_hcore()+dh
        mf.get_hcore = lambda *args: core
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.kernel(dm0=dm)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def chain():
    return _scf(gto.M(atom=CHAIN, basis='cc-pvdz', verbose=0, max_memory=8000))


@pytest.fixture(scope='module')
def water():
    return _scf(gto.M(atom=WATER, basis='6-31g', verbose=0, max_memory=8000))


def _fd(mf, kw, *, dh=None, xyz=None, h=2e-4, df=False):
    def energy(step):
        mol = mf.mol
        if xyz is not None:
            mol = mol.set_geom_(mol.atom_coords()+step*xyz, unit='bohr', inplace=False)
        moved = _scf(mol, df=df, dh=None if dh is None else step*dh, dm=mf.make_rdm1())
        return CIM(moved, **kw).kernel().e_tot
    return (energy(h)-energy(-h))/(2*h)


@pytest.mark.parametrize('frozen', [0, 1])
def test_full_mp2_gradient(water, frozen):
    kw = dict(integrals='exact', distance=30., frozen=frozen)
    r = CIM(water, **kw).response()
    grad = r.gradient()
    parent = mp.MP2(water, frozen=frozen).run()
    assert abs(parent.e_corr-r.result.e_corr) < 1e-10
    np.testing.assert_allclose(grad, parent.nuc_grad_method().kernel(), atol=1e-7, rtol=0.)
    np.testing.assert_allclose(r.gradient([3, 1]), grad[[3, 1]], atol=1e-11)
    assert abs(r.diagnostics['replay_error']) < 2e-12
    assert np.max(abs(r.gradient().sum(axis=0))) < 2e-9


@pytest.mark.parametrize('integrals', ['exact', 'ri'])
@pytest.mark.parametrize('distant', ['average', 'dipole', 'none'])
def test_truncated_gradients(chain, integrals, distant):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.03, distant=distant)
    if integrals == 'ri':
        kw.update(virtual_threshold=.075, ao_cut=.42, auxbasis='cc-pvdz-ri')
    model = CIM(chain, **kw)
    g = model.nuc_grad_method()
    grad = g.kernel()
    r = g.response
    assert len(model.clusters) > 1
    assert min(x[0] for x in r.diagnostics['virtual_ranks']) < chain.mol.nao-model.nocc
    if integrals == 'ri':
        assert min(len(x.ao_atoms) for x in model.jobs()) < chain.mol.natm
    if distant != 'none':
        assert abs(r.result.parts[distant]) > 1e-9
    assert r.diagnostics['boys_0']['lambda_solves'] == 1
    assert r.diagnostics['rhf']['lambda_solves'] == 1
    assert abs(r.diagnostics['replay_error']) < 5e-11
    assert np.max(abs(grad.sum(axis=0))) < 1e-8
    xyz = np.array([[.13, -.3, 0.], [.18, -.41, .33], [-.12, 0., .33], [.77, -.35, .19]])
    for step in [2e-4, 1e-4]:
        assert abs(_fd(chain, kw, xyz=xyz, h=step)-(grad*xyz).sum()) < 8e-8


@pytest.mark.parametrize('integrals', ['ri', 'exact'])
def test_frozen_core_density_and_dipole(water, integrals):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.03, distant='dipole')
    r = CIM(water, **kw).response()
    dm = r.make_rdm1()
    np.testing.assert_allclose(dm, r.make_rdm1(with_mf=False)+water.make_rdm1(), atol=1e-13)
    assert abs((dm*water.get_ovlp()).sum()-water.mol.nelectron) < 5e-10
    off = np.random.default_rng(29).normal(size=dm.shape)
    np.fill_diagonal(off, 0.)
    off = .07*(off+off.T)
    assert abs(_fd(water, kw, dh=off, h=2e-5)-(dm*off).sum()) < 1e-7
    axis = 1
    dip = r.dip_moment(unit='AU')
    nuc = water.mol.atom_charges() @ water.mol.atom_coords()
    electronic = _fd(water, kw, dh=water.mol.intor('int1e_r')[axis], h=1e-5)
    assert abs(nuc[axis]-electronic-dip[axis]) < 2e-7
    np.testing.assert_allclose(r.dip_moment(origin=[.3, 2., -.4]), AU2DEBYE*dip, atol=1e-10)


def test_dfhf_orbital_relaxation_and_ao_metric(water):
    mf = _scf(water.mol, df=True)
    kw = dict(distance=1.95, virtual_threshold=.03, distant='dipole', auxbasis='cc-pvdz-ri')
    g = CIM(mf, **kw).nuc_grad_method().kernel()
    xyz = np.array([[.7, -.3, 0.], [.18, -.41, .33], [-.12, 0., .33], [.77, -.35, .19]])
    assert abs(_fd(mf, kw, xyz=xyz, h=1e-4, df=True)-(g*xyz).sum()) < 8e-8


def test_fixed_pivot_schur_derivative():
    # Nonzero discarded Schur complement. The derivative of the bare
    # four-center tensor and that of the truncated factorization differ.
    rng = np.random.default_rng(173)
    piv = rng.permutation(11)
    p = piv[:7]
    low = rng.normal(size=(11, 7))
    low[p] = np.tril(low[p])+4*np.eye(7)
    a = low @ low.T
    a[piv[7:], piv[7:]] += 5e-5
    v = rng.normal(size=a.shape)
    v += v.T
    bar = rng.normal(size=a.shape)

    def value(h):
        b = a+h*v
        return (bar*(b[:, p] @ np.linalg.solve(b[np.ix_(p, p)], b[p]))).sum()

    fd = (value(1e-5)-value(-1e-5))/2e-5
    assert abs(fd-(bar*v).sum()) > .1
    _cd_pullback(np, bar, low, piv)
    assert abs(fd-(bar*v).sum()) < 3e-8


def test_invalid_and_restarted_driver(chain):
    with pytest.raises(NotImplementedError, match='MP2'):
        CIM(chain, 'dlpno-ccsd').response()
    with pytest.raises(NotImplementedError, match='MP2'):
        CIM(chain, 'dlpno-mp2').nuc_grad_method()
    g = CIM(chain).nuc_grad_method()
    g.kernel([0])
    for indices in ([0, 0], [], [chain.mol.natm], [False]):
        with pytest.raises(ValueError, match='atmlst'):
            g.kernel(indices)
        assert g.de is g.response is None
    c = chain.mo_coeff[:, :chain.mol.nelectron//2]
    with pytest.raises(RuntimeError, match='Boys'):
        CIM(chain, distance=.02, c_lmo=c).response()
    # A complete domain does not need a localization convention.
    r = CIM(chain, c_lmo=c, distance=50.).response()
    with pytest.raises(ValueError, match='origin'):
        r.dip_moment(origin=[0., np.inf, 0.])
    with pytest.raises(ValueError, match='unit'):
        r.dip_moment(unit='nm')
    model = CIM(chain).build()
    cutoff = np.linalg.norm(model.centroids[0]-model.centroids[1])
    with pytest.raises(ValueError, match='distance selection boundary'):
        CIM(chain, distance=cutoff).response()


def test_shared_environment_and_merged_central_weights():
    # The two x-axis orbitals occur in the identical environments on y
    # as well as in a different environment on z including a sixth He.
    atom = [('He', (1.8, 0, 0)), ('He', (-1.8, 0, 0)), ('He', (0, 1.2, 0)),
            ('He', (0, -1.2, 0)), ('He', (0, 0, 1.3)), ('He', (0, 0, 3.))]
    mf = _scf(gto.M(atom=atom, basis='6-31g', verbose=0))
    kw = dict(distance=2.55, integrals='exact')
    r = CIM(mf, **kw).response()
    split = CIM(mf, **kw, merge=False).response()
    assert len(r.result.clusters) < len(split.result.clusters)
    assert any(count == 3 for _, count in r.result.outside_pairs.values())
    np.testing.assert_allclose(r.gradient(), split.gradient(), atol=2e-11, rtol=0.)
    np.testing.assert_allclose(r.make_rdm1(), split.make_rdm1(), atol=2e-11, rtol=0.)
    xyz = np.random.default_rng(581).normal(size=(6, 3))
    assert abs(_fd(mf, kw, xyz=xyz, h=1e-4)-(r.gradient()*xyz).sum()) < 8e-8


@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
@pytest.mark.parametrize('integrals', ['ri', 'exact'])
@pytest.mark.parametrize('distant', ['average', 'dipole'])
def test_device_response(chain, integrals, distant):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.03, distant=distant)
    host = CIM(chain, **kw).response()
    device = CIM(chain.to_gpu(), **kw).response()
    assert device.diagnostics['backend'] == 'cupy'
    assert device.diagnostics['virtual_ranks'] == host.diagnostics['virtual_ranks']
    assert abs(device.diagnostics['replay_error']) < 2e-10
    np.testing.assert_allclose(device.make_rdm1(), host.make_rdm1(), atol=3e-9, rtol=0.)
    np.testing.assert_allclose(device.gradient(), host.gradient(), atol=3e-9, rtol=0.)


def test_native_engrad_dispatch_archive():
    rows = {(r['system'], r['cimthresh']): r for r in json.loads(DATA.read_text())}
    assert len(rows) == 6
    for name, values in CASES.items():
        ordinary = rows[name, 'off']['points']['engrad']
        for value, n in zip(values, (None, 1, 2), strict=True):
            r = rows[name, value]
            p = r['points']
            assert len(p) == 6
            assert all(x['version'] == '7.0.0' and x['normal'] and not x['returncode']
                       for x in p.values())
            assert all(x['subsystems'] == n for k, x in p.items() if k != 'engrad')
            assert p['engrad'] == ordinary
            assert ordinary['ri_mp2_gradient'] and ordinary['subsystems'] is None
            fd = [(p[str(h)]['final']-p[str(-h)]['final'])/(2*h) for h in STEPS]
            assert fd == r['fd_z']
            delta = (4*fd[1]-fd[0])/3-ordinary['gradient'][-1][-1]
            if n == 2:
                assert abs(p['sp']['final']-ordinary['final']) > 4e-7
                assert abs(delta) > 1e-5
            else:
                assert p['sp']['final'] == ordinary['final']
                assert abs(delta) < 1e-7
